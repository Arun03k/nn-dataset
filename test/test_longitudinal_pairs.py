import csv
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path

from ab.nn.util.age_longitudinal import exclusions
from ab.nn.util.longitudinal_pairs import Photo, TrainSampler, both_directions, export_split, pair, partition


def rows_for(subject, split, ages, offset=0):
    return [dict(path=f"{offset+i}_photo.jpg", age_years=str(age), split=split, subject_id=subject)
            for i, age in enumerate(ages)]


class SignedPairTests(unittest.TestCase):
    def test_orientation_ignores_labels_paths_and_argument_order(self):
        a, b = Photo(17, "anchor", 10), Photo(3, "query", 31)
        first = pair("s", a, b)
        self.assertEqual(first, pair("s", b, a))
        changed = pair("s", Photo(17, "anchor", 31), Photo(3, "query", 10))
        self.assertEqual((first["pair_id"], first["anchor"]), (changed["pair_id"], changed["anchor"]))
        self.assertEqual(first["delta_age"], -changed["delta_age"])
        renamed = pair("s", Photo(17, "Z_31", 31), Photo(3, "A_10", 10))
        self.assertEqual(first["pair_id"], renamed["pair_id"])
        self.assertEqual(renamed["anchor"] == "Z_31", first["anchor"] == "anchor")

    def test_reverse_rows_share_unit_and_signed_target(self):
        p = pair("s", Photo(9, "a", 19), Photo(7, "z", 10))
        p["delta_age"] = str(p["delta_age"])
        a, b = both_directions(p)
        self.assertEqual(a["pair_id"], b["pair_id"])
        self.assertEqual(a["anchor"], b["query"])
        self.assertEqual(a["delta_age"], 9 if a["query"] == "a" else -9)
        self.assertEqual(a["delta_age"], -b["delta_age"])

    def test_audit_and_global_duplicate_components(self):
        rows = rows_for("a", "train", [10, 10, 20, 20, 42])
        rows += rows_for("b", "train", [20], 8)
        groups = [("0_photo.jpg", "1_photo.jpg"), ("2_photo.jpg", "3_photo.jpg"),
                  ("3_photo.jpg", "8_photo.jpg")]
        removed = exclusions({r["path"]: r for r in rows}, groups)
        parts = partition(rows, removed)
        self.assertEqual({p.number for p in parts["train"]["a"]}, {0, 4})
        self.assertNotIn("b", parts["train"])
        with self.assertRaises(ValueError):
            partition(rows + rows_for("a", "test", [11], 12), {})
        with self.assertRaises(ValueError):
            partition(rows + [dict(rows[0], path="0_another_photo.jpg")], {})

    def test_manifest_mapping_ties_and_replay(self):
        rows = rows_for("s", "test", [15, 15, 10])
        subjects = partition(rows, {})["test"]
        old = {}
        for i, (a, b, d) in enumerate([(0, 1, 0), (2, 0, 5), (2, 1, 5)]):
            old[(rows[a]["path"], rows[b]["path"])] = dict(subject_id="s", pair_id=str(i),
                    true_gap=str(d), interval="5-9" if d else "same-labelled-age")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "manifest.csv"
            counts = export_split(path, subjects, old.copy())
            self.assertEqual(counts["different"], [2, 1])
            self.assertEqual(counts["same"], [1, 1])
            with path.open(newline="") as stream:
                exported = list(csv.DictReader(stream))
            self.assertEqual({r["l1_pair_id"] for r in exported}, {"0", "1", "2"})
            replay = Path(temp) / "replay.csv"
            export_split(replay, partition(rows[::-1], {})["test"], old.copy())
            self.assertEqual(path.read_bytes(), replay.read_bytes())
            with self.assertRaises(ValueError):
                export_split(Path(temp) / "bad.csv", subjects, {**old, ("extra", "extra2"): {}})

    def test_training_balance_isolation_and_replay(self):
        rows = rows_for("a", "train", [8, 8, 10, 15, 23, 45])
        rows += rows_for("b", "train", [8, 9], 10) + rows_for("c", "train", [7, 7], 20)
        rows += rows_for("v", "val", [9, 20], 30) + rows_for("t", "test", [6, 8], 40)
        sampler = TrainSampler(partition(rows, {}))
        first = sampler.epoch(3)
        self.assertEqual(first, TrainSampler(partition(rows[::-1], {})).epoch(3))
        self.assertNotEqual(first, sampler.epoch(4))
        self.assertNotEqual(first, sampler.epoch(3, seed=10))
        self.assertEqual(Counter(r["subject_id"] for r in first), {"a": 32, "b": 32})
        self.assertEqual(Counter(r["interval"] for r in first if r["subject_id"] == "a"),
                         dict.fromkeys(["1-4", "5-9", "10-19", "20+"], 8))
        balance = defaultdict(int)
        for r in first:
            self.assertNotEqual(r["delta_age"], 0)
            balance[r["pair_id"]] += 1 if r["delta_age"] > 0 else -1
        self.assertFalse(any(balance.values()))
        with self.assertRaises(ValueError):
            sampler.epoch(0, pairs_per_subject=0)

    def test_sampler_support_matches_exhaustive_pairs(self):
        rows = rows_for("a", "train", [1, 1, 2, 5, 6, 10, 11, 20, 21])
        parts = partition(rows, {})
        photos = parts["train"]["a"]
        expected = {pair("a", a, b)["pair_id"] for a in photos for b in photos if a.age < b.age}
        sampled = TrainSampler(parts).epoch(0, pairs_per_subject=4096)
        self.assertEqual({p["pair_id"] for p in sampled}, expected)
