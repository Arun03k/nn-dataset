import unittest

from ab.nn.util.age_longitudinal import build_pairs, exclusions, interval, score, subject_metrics


class LongitudinalTests(unittest.TestCase):
    def setUp(self):
        self.rows = {path: dict(subject_id=subject, age_years=age, split=split)
                     for path, subject, age, split in [
                         ("z", "A", 18, "test"), ("a", "A", 22, "test"),
                         ("b", "A", 22, "test"), ("y", "B", 50, "test"),
                         ("x", "B", 70, "test"), ("v", "V", 30, "val")]}

    def test_order_isolation_and_repeatable_manifest(self):
        pairs, flow = build_pairs(self.rows, {})
        self.assertEqual([(p["anchor"], p["query"]) for p in pairs],
                         [("z", "a"), ("z", "b"), ("a", "b"), ("y", "x")])
        self.assertEqual(flow["all"]["eligible"], 3)
        self.assertEqual(len({p["pair_id"] for p in pairs}), 4)
        self.assertEqual(build_pairs(dict(reversed(self.rows.items())), {}), (pairs, flow))

    def test_transitive_exact_and_reviewed_groups(self):
        groups = [("a", "b"), ("b", "z"), ("a", "b")]
        removed = exclusions(self.rows, groups)
        self.assertEqual(removed, dict.fromkeys(("a", "b", "z"), "conflicting_labels"))
        pairs, flow = build_pairs(self.rows, removed)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(flow["all"]["conflicting_labels"], 2)
        self.assertEqual(flow["all"]["subjects_after"], 1)
        self.assertEqual(flow["same-labelled-age"]["conflicting_labels"], 1)

    def test_same_age_redundancy(self):
        removed = exclusions(self.rows, [("b", "a")])
        self.assertEqual(removed, {"b": "redundant_copy"})
        _, flow = build_pairs(self.rows, removed)
        self.assertEqual(flow["all"]["redundant_copy"], 1)
        self.assertEqual(flow["same-labelled-age"]["redundant_copy"], 1)

    def test_bin_edges(self):
        self.assertEqual([interval(g) for g in (0, 1, 4, 5, 9, 10, 19, 20, 99)],
                         ["same-labelled-age", "1-4", "1-4", "5-9", "5-9",
                          "10-19", "10-19", "20+", "20+"])

    def test_scoring_ties_macro_rmse_and_sign(self):
        pairs, _ = build_pairs(self.rows, {})
        _, m = score(pairs, dict(z=20, a=19, b=20, y=50, x=70))
        pair, macro = m["all"]["pair"], m["all"]["macro"]
        self.assertAlmostEqual(pair["mae"][0], 3)
        self.assertAlmostEqual(pair["bias"][0], -3)
        self.assertAlmostEqual(pair["strict_inversion"][0], 1/3)
        self.assertAlmostEqual(pair["non_increase"][0], 2/3)
        self.assertAlmostEqual(macro["mae"][0], 2.25)
        self.assertAlmostEqual(macro["rmse"][0], (41/2)**0.5/2)
        self.assertEqual(m["same-labelled-age"]["pair"]["mean_absolute_difference"][0], 1)

    def test_subject_bootstrap(self):
        data = [[4, 0, 0, 0, 0, 0], [1, 8, 64, 8, 0, 0]]
        values = subject_metrics(data, seed=3, draws=100)
        self.assertEqual(values, subject_metrics(data, seed=3, draws=100))
        self.assertEqual(values["pair"]["mae"], [1.6, 0, 8])
        self.assertEqual(values["macro"]["mae"], [4, 0, 8])
