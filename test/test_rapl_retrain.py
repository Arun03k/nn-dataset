"""B3.2 protocol tests without AgeDB, upstream source or CUDA."""
import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ab.nn.util.rapl_retrain import best_epoch, fit, initialize, support, training_csv


class ProtocolTests(unittest.TestCase):
    def test_select_thesis_folds_before_support(self):
        rows, official = [], []
        for i, fold in enumerate(("train", "val", "test", "train", "val"), start=1):
            name = f"{i}_Person{i}_{i}_f.jpg"
            rows.append(dict(path="AgeDB/" + name, split=fold, age_years=i, subject_id=f"Person{i}"))
            official.append(dict(filename=name, age=str(i), gender="1", fold="test"))
        removed = {rows[3]["path"]: "conflicting_labels", rows[4]["path"]: "redundant_copy"}
        data = training_csv(rows, removed, official)
        selected = list(csv.DictReader(io.StringIO(data.decode())))
        self.assertEqual(["train", "val"], [r["fold"] for r in selected])
        self.assertEqual([1], support(selected))
        with self.assertRaises(ValueError):
            support(official)
        with self.assertRaises(ValueError):
            training_csv(rows, removed, official[1:])
        official[0]["gender"] = "0"
        with self.assertRaises(ValueError):
            training_csv(rows, removed, official)

    def test_reject_other_weights_before_deserialization(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "ir50_imdb.pt"
            path.write_bytes(b"wrong model")
            with self.assertRaisesRegex(ValueError, "IMDB-Clean"):
                initialize(None, path)

    def test_validation_only_and_ties(self):
        history = [dict(epoch=i, train_mae=-i, val_mae=v) for i, v in enumerate([8, 4, 4, 5], 1)]
        self.assertEqual(2, best_epoch(history))
        with self.assertRaises(ValueError):
            best_epoch(history + [dict(epoch=5, val_mae=float("nan"))])

    def test_interruption_restores_scheduler_references_and_selection(self):
        import torch
        import pandas as pd

        class Loader:
            dataset = SimpleNamespace(filenames=["train.jpg"])

            def __len__(self):
                return 1

        steps, banks = [], []

        def train(loader, model, refs, device, age, gender, pos, labels, opt, errors, features, use, gp):
            self.assertEqual(bool(steps), use)
            self.assertEqual(use, refs is not None)
            model(torch.ones(1, 1)).sum().backward()
            opt.step()
            opt.zero_grad()
            steps.append(opt.param_groups[0]["lr"])
            return 1., 0, 0, pd.DataFrame([dict(filename="train.jpg", age=5)]), torch.zeros(1, 256)

        def select(paths, device):
            banks.append(paths[0].parent.name)
            return torch.load(paths[1], weights_only=True)

        def val(*args):
            return abs(3 - len(steps)), 0, 0

        def execute(resume):
            fit(torch.nn.Linear(1, 1), (Loader(), Loader()), torch.tensor([5]), output, resume)

        with tempfile.TemporaryDirectory() as root, contextlib.ExitStack() as stack:
            output = Path(root) / "run"
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(patch.dict(sys.modules, {"phase": SimpleNamespace(train=train, val=val),
                                                        "utils": SimpleNamespace(select_refs=select)}))
            for name, result in dict(get_device_name="mock", reset_peak_memory_stats=None,
                                     max_memory_allocated=0, max_memory_reserved=0,
                                     get_rng_state=torch.get_rng_state(), set_rng_state=None).items():
                stack.enter_context(patch.object(torch.cuda, name, return_value=result))
            def interrupt(paths, device):
                if len(steps) == 11:
                    raise InterruptedError
                return select(paths, device)

            with patch.object(sys.modules["utils"], "select_refs", interrupt):
                with self.assertRaises(InterruptedError):
                    execute(False)
            self.assertFalse((output / "selected.json").exists())
            execute(True)
            self.assertEqual(30, len(steps))
            self.assertEqual(["epoch-01", "epoch-02"] + ["epoch-03"] * 27, banks)
            for i, lr in enumerate(steps):
                self.assertAlmostEqual(lr, 1e-5 * 0.1 ** (i // 10), places=12)
            self.assertEqual(3, json.loads((output / "selected.json").read_text())["epoch"])
            with self.assertRaises(ValueError):
                execute(True)


if __name__ == "__main__":
    unittest.main()
