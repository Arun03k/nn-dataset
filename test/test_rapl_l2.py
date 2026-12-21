"""Synthetic B3.2 scoring checks without test images or predictions."""
import io
import json
import math
import tarfile
import tempfile
import unittest
from pathlib import Path

from ab.nn.util import rapl_retrain
from ab.nn.util.rapl_l2 import compare, selection


class PairedTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(split="test", subject_id=p[0], path=p, age_years=a)
                     for p, a in zip(["A1", "A2", "A3", "B1", "B2"], [11, 12, 12, 30, 40])]
        self.rapl = dict(A1=10, A2=9, A3=10, B1=30, B2=40)
        self.mobile = {r["path"]: r["age_years"] for r in self.rows}
        self.pairs = [dict(pair_id=i, subject_id=x[0], anchor=x, query=y, delta_age=d, interval=g)
                      for i, (x, y, d, g) in enumerate([("A2", "A1", -1, "1-4"), ("A1", "A3", 1, "1-4"),
                                                       ("A2", "A3", 0, "same-labelled-age"),
                                                       ("B1", "B2", 10, "10-19")])]

    def test_signed_gaps_ties_and_subject_weighting(self):
        details, result = compare(self.rows, self.pairs, self.rapl, self.mobile, 100)
        self.assertEqual(details[0]["error"], 2)
        self.assertEqual(result["all"]["n"], 3)
        self.assertEqual(result["all"]["pooled"]["rapl"]["mae"][0], 1)
        self.assertEqual(result["all"]["macro"]["rapl"]["mae"][0], 0.75)
        self.assertEqual(result["1-4"]["pooled"]["rapl"]["strict_inversion"][0], 0.5)
        self.assertEqual(result["1-4"]["pooled"]["rapl"]["non_increase"][0], 1)
        self.assertEqual(result["same-labelled-age"]["macro"]["rapl"]["mean_absolute_difference"][0], 1)
        self.assertAlmostEqual(result["images"]["pooled"]["rapl"]["rmse"][0], math.sqrt(14 / 5))

    def test_matched_resampling_identical_predictions(self):
        _, result = compare(self.rows, self.pairs, self.rapl, self.rapl, 100)
        for group in result.values():
            for kind in ("macro", "pooled"):
                for interval in group[kind]["difference"].values():
                    self.assertEqual(interval, [0, 0, 0])

    def test_invalid_links_and_coverage(self):
        with self.assertRaises(ValueError):
            compare(self.rows, self.pairs, {}, self.mobile, 50)
        self.pairs[0]["delta_age"] = 1
        with self.assertRaises(ValueError):
            compare(self.rows, self.pairs, self.rapl, self.mobile, 50)
        self.pairs[0]["query"] = "B2"
        with self.assertRaises(ValueError):
            compare(self.rows, self.pairs, self.rapl, self.mobile, 50)


class SelectionTests(unittest.TestCase):
    def test_require_complete_history_correct_winner_and_digest(self):
        source = Path(rapl_retrain.__file__).read_text(encoding="utf-8").encode()
        contract = dict(script=rapl_retrain.sha(source), source=rapl_retrain.CODE_SHA,
                        pretrained=rapl_retrain.IMDB_SHA, images=rapl_retrain.JPEG_SHA,
                        csv=rapl_retrain.INPUT_SHA, epochs=30, seed=123, batch=64)
        history = [dict(epoch=i + 1, lr=1e-5 * 0.1 ** (i // 10), train_mae=31-i, val_mae=abs(7-i))
                   for i in range(30)]
        winner = dict(epoch=8, val_mae=0, sha256=rapl_retrain.sha(b"winner"))
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            (path / "ssh.exit").write_text("0")
            (path / "progress.log").write_text("B32_COMPLETE\n")

            def read(rows, chosen, weights):
                with tarfile.open(path / "result.tar", "w") as archive:
                    for name, value in (("run.json", contract), ("selected.json", chosen),
                                        ("snapshots/epoch-30/history.json", rows),
                                        ("snapshots/epoch-08/weights.pt", weights)):
                        data = value if isinstance(value, bytes) else json.dumps(value).encode()
                        info = tarfile.TarInfo(name)
                        info.size = len(data)
                        archive.addfile(info, io.BytesIO(data))
                return selection(path)

            self.assertEqual(read(history, winner, b"winner")[2], winner)
            with self.assertRaisesRegex(ValueError, "Incomplete history"):
                read(history[:-1], winner, b"winner")
            with self.assertRaisesRegex(ValueError, "selection mismatch"):
                read(history, dict(winner, epoch=9), b"winner")
            with self.assertRaisesRegex(ValueError, "winning weights"):
                read(history, winner, b"wrong")
