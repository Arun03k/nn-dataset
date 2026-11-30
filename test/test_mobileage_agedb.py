import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from ab.nn.util.age_evaluation import export
from ab.nn.util.agedb_integrity import inspect_images
from ab.nn.util.mobileage_agedb import FROZEN_SHA, score, verify_audit


class MobileAgeEvaluationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        directory = self.root / "AgeDB"
        directory.mkdir()
        self.rows = []
        rng = np.random.default_rng(42)
        for i, (age, split) in enumerate([(30, "train"), (41, "val"), (18, "test"), (98, "test")]):
            path = f"AgeDB/{i}_Fixture{i}_{age}_f.jpg"
            pixels = rng.integers(0, 256, (41, 57, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(self.root / path)
            self.rows.append(dict(path=path, subject_id=f"Fixture{i}", age_years=str(age), split=split))

    def test_pixel_audit_binding(self):
        with self.assertRaisesRegex(ValueError, "pixel audit"):
            verify_audit(self.rows, self.root, {"status": "ok", "command": "inspect"})
        report = {"status": "ok", "command": "audit", "manifest_sha256": FROZEN_SHA}
        inspect_images(self.root / "AgeDB", self.rows, report)
        verify_audit(self.rows, self.root, report)
        (self.root / self.rows[-1]["path"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "inventory differs"):
            verify_audit(self.rows, self.root, report)

    @unittest.skipUnless(os.environ.get("TEST_MOBILEAGE_ONNX"), "requires archived B2.1 Git blob")
    def test_frozen_onnx_inference_and_export(self):
        details, report = score(self.rows, self.root)
        repeat, _ = score(self.rows, self.root)
        values = [d["predicted_years"] for d in details]
        self.assertEqual(values, [d["predicted_years"] for d in repeat])
        self.assertEqual([d["path"] for d in details], [r["path"] for r in self.rows[2:]])
        self.assertAlmostEqual(report["mae_years"], (abs(values[0]-18) + abs(values[1]-98)) / 2)
        self.assertEqual(report["age_above_output_range"]["n"], 1)
        self.assertLessEqual(report["age_above_output_range"]["mean_signed_error_years"], -3)
        self.assertGreater(report["forward_ms"]["median"], 0)
        out = self.root / "run"
        export(out, details, report)
        self.assertEqual(json.loads((out / "summary.json").read_text())["n"], 2)
        with self.assertRaises(FileExistsError):
            export(out, details, report)
