"""Synthetic N1 regression checks. No external weights, faces or databases."""
import unittest

import numpy as np
from PIL import Image
import torch

from ab.nn.transform import face_n1 as fx
from ab.nn.util.face_n1 import p0, tensor
from ab.nn.util.face_n1_score import observations, samples, score


def mesh():
    points = np.full((478, 2), [100., 84.])
    points[[33, 133]] = [76., 80.]
    points[[362, 263]] = [124., 88.]
    points[[10, 152]] = [[100., 18.], [100., 192.]]
    return points


class Geometry(unittest.TestCase):
    def setUp(self):
        self.rgb = Image.fromarray(np.random.default_rng(42).integers(
            0, 256, (200, 200, 3), dtype=np.uint8))

    def test_control_and_padding(self):
        image = self.rgb.crop((0, 0, 200, 100))
        direct, _, _ = fx.geometry(image, "direct")
        self.assertTrue(torch.equal(tensor(direct), p0.mobileage_eval(p0.NORM)(image)))
        padded, mask, _ = fx.geometry(image, "pad")
        self.assertEqual(mask.sum(), 224 * 112)
        self.assertTrue(mask[56:168].all())
        for color in fx.COLORS:
            out = fx.lighting(padded, mask, color, np.array([.9, 1, 1.1]))
            self.assertTrue((np.asarray(out)[~mask] == fx.FILL).all())

    def test_similarity_maps_eyes_and_contains_contour(self):
        pts = mesh()
        affine, info = fx.similarity([pts], (200, 200))
        matrix = np.reshape(affine, (2, 3))
        linear = matrix[:, :2]
        self.assertGreater(np.linalg.det(linear), 0)
        np.testing.assert_allclose(linear.T @ linear, np.eye(2) * np.linalg.det(linear), atol=1e-12)
        uv = np.linalg.solve(linear, (pts - matrix[:, 2]).T).T / 224
        np.testing.assert_allclose(uv[[33, 362], 1], .42)
        self.assertAlmostEqual(uv[362, 0] - uv[33, 0], info["target_span"])
        self.assertTrue(np.all((uv >= .03 - 1e-10) & (uv <= .97 + 1e-10)))

    def test_fallback(self):
        direct = fx.geometry(self.rgb, "direct")[0]
        for faces in ([], [mesh(), mesh()], [np.zeros((478, 2))], [mesh() * np.nan]):
            result, _, info = fx.geometry(self.rgb, "align", lambda _: faces)
            self.assertNotEqual(info["status"], "aligned")
            self.assertEqual(result.tobytes(), direct.tobytes())

    def test_all_twelve_deterministic(self):
        def generate():
            for geometry in fx.GEOMETRIES:
                im, mask, info = fx.geometry(self.rgb, geometry, lambda _: [mesh()])
                if geometry == "align":
                    self.assertEqual(info["status"], "aligned")
                for color in fx.COLORS:
                    output = fx.lighting(im, mask, color, fx.gains(self.rgb)[0])
                    values = tensor(output)
                    self.assertEqual(tuple(values.shape), (3, 224, 224))
                    self.assertTrue(torch.isfinite(values).all())
                    yield output.tobytes()
        outputs = list(generate())
        self.assertEqual(len(outputs), 12)
        self.assertEqual(outputs, list(generate()))

    def test_extreme_colors_and_gamma_order(self):
        for rgb in [(0, 0, 0), (0, 0, 255)]:
            gains, valid = fx.gains(Image.new("RGB", (4, 4), rgb))
            self.assertFalse(valid)
            np.testing.assert_equal(gains, np.ones(3))
        im = Image.new("RGB", (1, 1), (255, 64, 32))
        gain, valid = fx.gains(im)
        self.assertTrue(valid)
        out = fx.lighting(im, None, "both", gain)
        expected = np.rint(255 * (np.minimum([255, 64, 32] * gain / 255, 1) ** .9))
        np.testing.assert_equal(out.getpixel((0, 0)), expected)


class Metrics(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(path=str(i), subject_id=s, age_years=a, split="val")
                     for i, (s, a) in enumerate(zip("aaabb", [10, 10, 13, 30, 50]))]
        self.pairs = [dict(subject_id=s, anchor=str(i), query=str(j), delta_age=d, interval=g)
                      for s, i, j, d, g in [('a', 0, 1, 0, 'same-labelled-age'),
                                           ('a', 2, 0, -3, '1-4'), ('a', 1, 2, 3, '1-4'),
                                           ('b', 3, 4, 20, '20+')]]
        self.pred = [dict(path=str(i), predicted_years=v) for i, v in enumerate([12, 14, 12, 30, 50])]

    def test_signed_ties_and_reductions(self):
        obs = {k: (s, v) for k, s, v in observations(self.rows, self.pairs, [self.pred])}
        ids, metrics = obs["all"]
        np.testing.assert_array_equal(metrics["bias"].ravel(), [-3, -5, 0])
        self.assertEqual(metrics["inversion"].sum(), 1)
        self.assertEqual(metrics["nonincrease"].sum(), 2)
        self.assertEqual(obs["same-labelled-age"][1]["spread"].item(), 2)
        result = samples(ids, metrics["mae"], 20)
        self.assertEqual(result["macro"][0, 0], 2)
        self.assertAlmostEqual(result["pooled"][0, 0], 8 / 3)
        self.assertAlmostEqual(samples(ids, metrics["mae"]**2, 20, True)["pooled"][0, 0],
                               np.sqrt(34 / 3))

    def test_identical_arms_and_bootstrap(self):
        records, interactions = score(self.rows, self.pairs, [self.pred] * 12)
        for r in records + interactions:
            np.testing.assert_allclose([r[k] for k in ("delta", "low", "high")], 0, atol=1e-12)

    def test_coverage_and_invalid_pairs(self):
        for preds, pairs in [(self.pred[:-1], self.pairs), (self.pred + self.pred, self.pairs),
                             (self.pred, self.pairs[:-1]), (self.pred, self.pairs + self.pairs),
                             (self.pred, [dict(self.pairs[1], delta_age=3)])]:
            with self.assertRaises(ValueError):
                list(observations(self.rows, pairs, [preds]))
