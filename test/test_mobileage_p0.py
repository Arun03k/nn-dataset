"""Protocol tests with generated labels, images and model parameters only."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import tarfile

import torch

from ab.nn.util.mobileage_p0 import (Meter, best, digest, initialize, load_common,
                                     new_model, partitions, validate, WEIGHTS)
from k8s.cvl import mobileage_pack, rapl_submit


class MobileAgeP0Tests(unittest.TestCase):
    def test_isolated_package_and_input_gate(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(mobileage_pack, "ROOT", Path(tmp)):
            root = Path(tmp)
            run = root / "out"
            run.mkdir()
            table = run / "table"
            table.write_bytes(b"fixture")
            (run / WEIGHTS).write_bytes(b"pretrain")
            target = run / "inputs.tgz"
            with self.assertRaises(ValueError):
                mobileage_pack.pack(run, table, target)
            self.assertFalse(target.exists())
            for name in mobileage_pack.SOURCES:
                path = root / f"ab/nn/{name}.py"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"")
            with patch("ab.nn.util.mobileage_p0.TABLE", digest(b"fixture")), \
                    patch("ab.nn.util.mobileage_p0.IMAGENET", digest(b"pretrain")):
                mobileage_pack.pack(run, table, target)
            with tarfile.open(target) as bundle:
                self.assertEqual(bundle.extractfile("ab/__init__.py").read(), b"")
                self.assertIn("ab/nn/util/mobileage_p0.py", bundle.getnames())
                self.assertEqual(bundle.extractfile("trainval.csv").read(), b"fixture")

    def test_submitter_keeps_protocols_separate(self):
        for prefix, marker, epochs in [("p0", "P0_COMPLETE", 50), ("rapl", "B32_COMPLETE", 30)]:
            script = rapl_submit.remote_script(prefix + "-train-123", "0" * 64, b"")
            self.assertIn(marker, script)
            self.assertIn(f"snapshots/epoch-{epochs}/history.json", script)

    def test_only_disjoint_train_and_val(self):
        a = dict(filename="1_alex_21_m.jpg", age="21", fold="train")
        b = dict(filename="2_bea_31_f.jpg", age="31", fold="val")
        parts, people = partitions([a, b])
        self.assertEqual(parts["val"][0]["age_years"], 31)
        self.assertEqual(people["train"], {"alex"})
        for invalid in [dict(b, fold="test"), dict(b, filename="3_alex_31_m.jpg"),
                        dict(b, age=21), dict(b, filename="1_bea_31_f.jpg")]:
            with self.assertRaises(ValueError):
                partitions([a, invalid])

    def test_metric_weights_short_batch_and_eval_mode(self):
        model = torch.nn.Sequential(torch.nn.Dropout(0.9), torch.nn.Identity())
        x, y = torch.tensor([[2.], [2.], [8.]]), torch.zeros(3, 1)
        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=2)
        self.assertEqual(validate(model, loader, "cpu"), (3.5, 4.))
        self.assertFalse(model.training)
        with self.assertRaises(ValueError):
            Meter().values(3)

    def test_selection_only_uses_validation_mae(self):
        records = [dict(epoch=i, val_mae=m, train_mae=4-i) for i, m in enumerate([8, 6, 6, 7], 1)]
        self.assertEqual(best(records[::-1])["epoch"], 2)
        with self.assertRaises(ValueError):
            best([dict(epoch=1, val_mae=float("nan"))])

    def test_independent_native_copies_and_digest_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "common.pt"
            net = new_model(torch.device("cpu"))
            torch.save(net.state_dict(), path)
            checksum = digest(path.read_bytes())
            with self.assertRaises(ValueError):
                initialize(path, torch.device("cpu"))
            with self.assertRaises(ValueError):
                load_common(path, "0" * 64)
            a, b = [load_common(path, checksum) for _ in range(2)]
            for name, value in a.state_dict().items():
                other = b.state_dict()[name]
                self.assertTrue(torch.equal(value, other))
                self.assertNotEqual(value.data_ptr(), other.data_ptr())
            self.assertEqual((a.train_min_age, a.train_max_age), (0., 116.))
            self.assertFalse(a.training)
            self.assertEqual(a.count_parameters(), 3234481)
