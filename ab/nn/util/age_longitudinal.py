"""L1 v1. Build a prediction-independent AgeDB pair manifest and score frozen estimates."""
import argparse
import hashlib
import itertools
import json
import math
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ab.nn.util.age_evaluation import evaluate
from ab.nn.util.age_manifest import read_csv, write_csv
from ab.nn.util.agedb_prepare import FROZEN_SHA, digest, frozen_rows

VERSION = "agedb-l1-v1"
BINS = ("same-labelled-age", "1-4", "5-9", "10-19", "20+")
METRICS = ("mae", "rmse", "bias", "strict_inversion", "non_increase")
REPO = Path(__file__).resolve().parents[3]
PRIVATE = REPO / "out"
AUDIT_SHA = "0b82adfe23c80b364b2251b75c1d80c24ba1b691062c91897157a142c6618d8b"
REVIEW_SHA = "be41b80829b023bd7df1fa60f0c8b290f70ffd26fddd56e1c037b0c57901c895"
CSV_SHA = "7eb3c777258c33a45b1bb35f75c01405ed226f8c036d02961c5c375465dce4cd"


def interval(gap):
    if gap == 0:
        return BINS[0]
    return BINS[1 + sum(gap >= edge for edge in (5, 10, 20))]


def exclusions(rows, groups):
    """Collapse overlapping reviewed groups transitively before adjudicating age conflicts."""
    components = {path: {path} for path in rows}
    for group in groups:
        members = set().union(*(components[path] for path in group))
        for path in members:
            components[path] = members
    removed = {}
    for path, group in components.items():
        labels = {(rows[p]["subject_id"], rows[p]["age_years"]) for p in group}
        if len(labels) > 1:
            removed[path] = "conflicting_labels"
        elif path != min(group):
            removed[path] = "redundant_copy"
    return removed


def build_pairs(rows, removed):
    subjects = defaultdict(list)
    for path, row in rows.items():
        if row["split"] == "test":
            subjects[row["subject_id"]].append((int(row["age_years"]), path))
    counts = defaultdict(Counter)
    identities = defaultdict(set)
    pairs = []
    for subject, images in sorted(subjects.items()):
        for (age, anchor), (later, query) in itertools.combinations(sorted(images), 2):
            gap = later - age
            band = interval(gap)
            reasons = {removed.get(p) for p in (anchor, query)}
            reason = "eligible"
            if "conflicting_labels" in reasons:
                reason = "conflicting_labels"
            elif "redundant_copy" in reasons:
                reason = "redundant_copy"
            for key in ([band, "all"] if gap else [band]):
                counts[key][reason] += 1
                identities[key, "before"].add(subject)
                if reason == "eligible":
                    identities[key, "after"].add(subject)
            if reason == "eligible":
                key = hashlib.sha256("\0".join((VERSION, anchor, query)).encode()).hexdigest()
                pairs.append(dict(pair_id=key, subject_id=subject, anchor=anchor, query=query,
                                  true_gap=gap, interval=band))
    flow = {k: dict(v, before=sum(v.values()), subjects_before=len(identities[k, "before"]),
                    subjects_after=len(identities[k, "after"])) for k, v in counts.items()}
    return pairs, flow


def subject_metrics(totals, *, same_age=False, seed=20261208, draws=10000):
    """Rows hold count, absolute error sum, squared error sum, error sum and two event counts."""
    data = np.asarray(totals, dtype=float)
    means = data[:, 1:] / data[:, :1]
    macro = means.copy()
    macro[:, 1] = np.sqrt(macro[:, 1])  # average the subjects' own RMSEs
    def estimates(weights):
        pooled = weights @ data[:, 1:] / (weights @ data[:, :1])
        pooled[:, 1] = np.sqrt(pooled[:, 1])
        return pooled, weights @ macro / weights.sum(axis=1, keepdims=True)

    n = len(data)
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=draws)
    results = {}
    for key, point, sample in zip(("pair", "macro"), estimates(np.ones((1, n))), estimates(weights)):
        bounds = np.quantile(sample, [0.025, 0.975], axis=0)
        names = ("mean_absolute_difference",) if same_age else METRICS
        results[key] = {name: [float(point[0, i]), *bounds[:, i].tolist()]
                        for i, name in enumerate(names)}
    return results


def score(pairs, predictions):
    totals = defaultdict(lambda: defaultdict(lambda: np.zeros(6)))
    details = []
    for row in pairs:
        gap = predictions[row["query"]] - predictions[row["anchor"]]
        err = gap - row["true_gap"]
        details.append(dict(pair_id=row["pair_id"], predicted_gap=gap, error=err))
        values = (1, abs(err), err * err, err, gap < 0, gap <= 0)
        bands = [row["interval"]]
        if row["true_gap"]:
            bands.append("all")
        for band in bands:
            totals[band][row["subject_id"]] += values
    metrics = {k: subject_metrics([v[s] for s in sorted(v)], same_age=k == BINS[0])
               for k, v in totals.items()}
    return details, metrics


def load_inputs():
    audit_dir = PRIVATE / "agedb-audit-20261205-01"
    primary = PRIVATE / "b22-mobileage-agedb-mirror-01"
    files = dict(manifest=PRIVATE / "age-phase0/subjects.csv", audit=audit_dir / "audit.json",
                 review=audit_dir / "visual-review.json", candidates=audit_dir / "review-details.json",
                 csv=primary / "predictions.csv", summary=primary / "summary.json")
    hashes = {k: digest(v.read_bytes()) for k, v in files.items()}
    rows = frozen_rows(files["manifest"])
    by_path = {r["path"]: r for r in rows}
    audit, review, summary = [json.loads(files[k].read_bytes()) for k in ("audit", "review", "summary")]
    expected = dict(manifest=FROZEN_SHA, audit=AUDIT_SHA, review=REVIEW_SHA, csv=CSV_SHA,
                    candidates=review["summary"]["review_details_sha256"])
    if any(hashes[k] != v for k, v in expected.items()):
        raise ValueError("Frozen input checksum mismatch")
    expected_blob = "06e54b68d99c6209ec6a7d21d7bb9e0f51aa006d"
    expected_sha = "efc23bce25533e028c88f9dbb90ba76060f3892ae631e7f5dfcbb8746bdb0a08"
    blob = subprocess.check_output(["git", "--no-lazy-fetch", "cat-file", "blob", expected_blob], cwd=REPO)
    if (digest(blob) != expected_sha or summary["checkpoint_sha256"] != expected_sha
            or summary["checkpoint_git_blob"] != expected_blob or summary["manifest_sha256"] != FROZEN_SHA
            or summary["audit_sha256"] != AUDIT_SHA or audit["manifest_sha256"] != FROZEN_SHA
            or summary["image_inventory_sha256"] != audit["image_inventory_sha256"]
            or summary["source_revision"] != audit["source_revision"]):
        raise ValueError("Checkpoint or audited source mismatch")

    groups = list(audit["rgb_pixel_duplicates"]) + list(audit["byte_duplicates"])
    groups.extend(p["paths"] for p in review["pairs"] if p["similar_composition"])
    removed = exclusions(by_path, groups)
    pairs, flow = build_pairs(by_path, removed)

    predictions = read_csv(files["csv"])
    checked, metrics = evaluate(rows, "test", predictions)
    for p in predictions:
        m = by_path[p["path"]]
        if (p["subject_id"] != m["subject_id"] or p["split"] != m["split"]
                or float(p["age_years"]) != float(m["age_years"])):
            raise ValueError("Prediction metadata mismatch")
    ages = {p["path"]: p["predicted_years"] for p in checked}
    repeat = read_csv(PRIVATE / "b22-mobileage-agedb-mirror-02/predictions.csv")
    if (len(repeat) != len(ages) or {p["path"]: float(p["predicted_years"]) for p in repeat} != ages
            or metrics["n"] != summary["n"] or metrics["n"] != 3299
            or metrics["manifest_audit"] != summary["manifest_audit"]
            or not math.isclose(metrics["mae_years"], summary["mae_years"], abs_tol=1e-12, rel_tol=0)
            or round(metrics["mae_years"], 6) != 10.629855):
        raise ValueError("B2.2 coverage, accuracy or repeat mismatch")
    test_removed = Counter(reason for p, reason in removed.items() if by_path[p]["split"] == "test")
    return pairs, ages, dict(version=VERSION, inputs=hashes, flow=flow, excluded_images=test_removed,
                             single_image_mae=metrics["mae_years"], seed=20261208, draws=10000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    target = parser.parse_args().output.resolve()
    if not target.is_relative_to(PRIVATE.resolve()) or target.exists():
        parser.error("Choose a fresh output directory under out/")
    subprocess.run(["git", "check-ignore", "-q", "--", str(target / "pairs.csv")], cwd=REPO, check=True)
    pairs, predictions, report = load_inputs()
    details, report["metrics"] = score(pairs, predictions)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        run = Path(temp) / "run"
        run.mkdir()
        for filename, rows in (("manifest.csv", pairs), ("pairs.csv", details)):
            write_csv(run / filename, rows[0].keys(), rows)
        report["pair_manifest_sha256"] = digest((run / "manifest.csv").read_bytes())
        (run / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        run.rename(target)


if __name__ == "__main__":
    main()
