"""Opt-in independent audit of an L1 export against private B2.2 rows and review decisions."""
import csv
import hashlib
import itertools
import json
import math
import os
import statistics
import unittest
from collections import Counter, defaultdict
from pathlib import Path


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def measurements(values, same_age):
    gaps, errors = zip(*values)
    mae = statistics.fmean(map(abs, errors))
    if same_age:
        return {"mean_absolute_difference": mae}
    return dict(mae=mae, rmse=math.sqrt(statistics.fmean(e**2 for e in errors)),
                bias=statistics.fmean(errors), strict_inversion=statistics.fmean(v < 0 for v in gaps),
                non_increase=statistics.fmean(v <= 0 for v in gaps))


@unittest.skipUnless(os.environ.get("L1_EXPORT"), "Set L1_EXPORT to the private L1 run directory")
class ExportAudit(unittest.TestCase):
    def test_pair_population_and_aggregates(self):
        run = Path(os.environ["L1_EXPORT"])
        out = Path(__file__).resolve().parents[1] / "out"
        src = out / "agedb-audit-20261205-01"
        report = json.loads((run / "summary.json").read_bytes())
        audit = json.loads((src / "audit.json").read_bytes())
        review = json.loads((src / "visual-review.json").read_bytes())
        predictions = records(out / "b22-mobileage-agedb-mirror-01/predictions.csv")
        images = {r["path"]: (r["subject_id"], int(float(r["age_years"])),
                               float(r["predicted_years"])) for r in predictions}
        graph = defaultdict(set)
        groups = list(audit["byte_duplicates"]) + [r["paths"] for r in review["pairs"]
                                                   if r["similar_composition"]]
        for group in groups:
            for a, b in itertools.combinations(group, 2):
                graph[a].add(b)
                graph[b].add(a)
        rejected = {}
        visited = set()
        for start in images:
            if start in visited:
                continue
            component = set()
            pending = [start]
            while pending:
                node = pending.pop()
                if node not in component:
                    component.add(node)
                    pending.extend(graph[node] - component)
            visited.update(component)
            if len({images[p][:2] for p in component}) > 1:
                rejected.update(dict.fromkeys(component, "conflicting_labels"))
            else:
                rejected.update(dict.fromkeys(component - {min(component)}, "redundant_copy"))

        manifest = records(run / "manifest.csv")
        scores = records(run / "pairs.csv")
        by_id = {r["pair_id"]: r for r in scores}
        self.assertEqual(len(by_id), len(scores))
        self.assertEqual(len(manifest), len(scores))
        outcomes = defaultdict(lambda: defaultdict(list))
        population = defaultdict(Counter)
        subjects_before = defaultdict(set)
        expected = set()
        for subject, rows in itertools.groupby(sorted(images.items(), key=lambda p: p[1][0]),
                                               key=lambda p: p[1][0]):
            for (p, (_, a, _)), (q, (_, b, _)) in itertools.combinations(rows, 2):
                d = abs(b-a)
                band = ("same-labelled-age" if not d else "1-4" if d < 5 else "5-9" if d < 10
                        else "10-19" if d < 20 else "20+")
                reasons = [rejected[path] for path in (p, q) if path in rejected]
                reason = min(reasons, default="eligible")
                for key in ([band, "all"] if d else [band]):
                    subjects_before[key].add(subject)
                    population[key][reason] += 1
                if not reasons:
                    expected.add((p, q, band) if (a, p) < (b, q) else (q, p, band))

        for row in manifest:
            p, q, band = row["anchor"], row["query"], row["interval"]
            expected.remove((p, q, band))
            s, a, pred_a = images[p]
            t, b, pred_b = images[q]
            self.assertEqual((s, t), (row["subject_id"], s))
            self.assertEqual(int(row["true_gap"]), b-a)
            pair_id = hashlib.sha256("\0".join(("agedb-l1-v1", p, q)).encode()).hexdigest()
            self.assertEqual(row["pair_id"], pair_id)
            value = by_id.pop(pair_id)
            gap, err = float(value["predicted_gap"]), float(value["error"])
            self.assertEqual((gap, err), (pred_b-pred_a, pred_b-pred_a-(b-a)))
            for key in ([band, "all"] if b > a else [band]):
                outcomes[key][s].append((gap, err))
        self.assertFalse(expected or by_id)

        for band, subjects in outcomes.items():
            same = band == "same-labelled-age"
            pooled = measurements(list(itertools.chain.from_iterable(subjects.values())), same)
            individual = [measurements(v, same) for v in subjects.values()]
            flow = report["flow"][band]
            self.assertEqual(flow["before"], population[band].total())
            self.assertEqual(flow["subjects_before"], len(subjects_before[band]))
            self.assertEqual(flow["subjects_after"], len(subjects))
            for reason, count in population[band].items():
                self.assertEqual(flow[reason], count)
            for name, result in pooled.items():
                target = report["metrics"][band]
                self.assertAlmostEqual(result, target["pair"][name][0], places=10)
                self.assertAlmostEqual(statistics.fmean(v[name] for v in individual),
                                       target["macro"][name][0], places=10)
