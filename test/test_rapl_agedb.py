"""Synthetic B3.1 checks. No AgeDB files, upstream checkout or GPU required."""
import tempfile
import unittest
from pathlib import Path

import torch

from ab.nn.util.rapl_agedb import SUPPORT, expected_age, load_checked, official_metrics, score


class CheckpointTests(unittest.TestCase):
    def load(self, state):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.pt"
            torch.save(state, path)
            return load_checked(torch.nn.Linear(2, 1), path)

    def test_strict_reload(self):
        state = torch.nn.Linear(2, 1).state_dict()
        loaded = self.load(state)
        self.assertFalse(loaded.training)
        for key, tensor in loaded.state_dict().items():
            self.assertTrue(torch.equal(state[key], tensor))

    def test_incomplete_extra_misshaped_and_nonfinite(self):
        state = torch.nn.Linear(2, 1).state_dict()
        for bad in ({"weight": state["weight"]}, dict(state, extra=torch.ones(1)),
                    dict(state, weight=torch.ones(2, 1)), dict(state, bias=torch.ones(1).double()),
                    dict(state, bias=torch.tensor([float("nan")]))):
            with self.subTest(keys=list(bad)), self.assertRaises(ValueError):
                self.load(bad)


class LabelTests(unittest.TestCase):
    def test_missing_two_and_unrounded_expectation(self):
        self.assertEqual(SUPPORT, [1] + list(range(3, 102)))
        probs = torch.zeros(3, 100)
        probs[0, 0], probs[0, 1] = 0.75, 0.25
        probs[1, 1] = probs[2, -1] = 1
        self.assertEqual(expected_age(probs, torch.tensor(SUPPORT)).tolist(), [1.5, 3, 101])

    def test_bad_probabilities(self):
        for value in (float("inf"), float("nan"), -1.0, 0.5):
            probs = torch.zeros(1, 100)
            probs[0, 0] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                expected_age(probs, torch.tensor(SUPPORT))


class MetricTests(unittest.TestCase):
    def test_require_complete_single_official_run(self):
        header = ("Device: cuda:0, random seed: 123\n"
                  "Dataset: agedb, number of age labels: 100, gender labels: True\n"
                  "Model: IR50_EVR_AgeRM_GP, batch size: 64, phase: test\nTESTING:\n")
        log = header + "AGE --- MAE: 4.1\nAGE --- CS: 60\nGENDER --- ACC: 92\n"
        self.assertEqual(official_metrics(log, "cuda:0"),
                         dict(mae=4.1, cs5_pct=60, gender_pct=92))
        for bad in (header, log + log, log.replace("64", "32"), log.replace("4.1", "nan"),
                    log.replace("cuda:0", "cpu")):
            with self.assertRaises(ValueError):
                official_metrics(bad, "cuda:0")

    def setUp(self):
        self.rows = [dict(filename=name, age="20", gender="0") for name in "abc"]
        self.preds = [dict(row, predicted_years=age, predicted_gender=gender)
                      for row, age, gender in zip(self.rows, ("15", "25", "29"), "001")]

    def test_short_final_batch_and_inclusive_threshold(self):
        metrics = score(self.rows, self.preds, batch_size=2)
        self.assertEqual(metrics["batches"], 2)
        self.assertEqual(metrics["within5"], 2)
        self.assertEqual(metrics["correct_gender"], 2)
        self.assertAlmostEqual(metrics["image"]["mae"], 19 / 3)
        self.assertEqual(metrics["batch"]["mae"], 7)
        for key in ("cs5_pct", "gender_pct"):
            self.assertAlmostEqual(metrics["image"][key], 200 / 3)
            self.assertEqual(metrics["batch"][key], 50)

    def test_no_rounding_before_cs(self):
        self.preds[1]["predicted_years"] = "25.01"
        self.assertEqual(score(self.rows, self.preds)["within5"], 1)

    def test_coverage_order_and_metadata(self):
        for rows in (self.preds[:-1], self.preds[::-1], self.preds + self.preds[:1],
                     [self.preds[0]] * 3):
            with self.assertRaises(ValueError):
                score(self.rows, rows)
        for key, value in (("age", "19"), ("gender", "1"), ("filename", "x"),
                           ("predicted_gender", "2"), ("predicted_years", "nan"),
                           ("predicted_years", "102")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                score(self.rows, [dict(self.preds[0], **{key: value}), *self.preds[1:]])


if __name__ == "__main__":
    unittest.main()
