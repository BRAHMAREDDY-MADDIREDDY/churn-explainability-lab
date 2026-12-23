import copy
import math
import unittest

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from churn import FEATURES, explain, generate, matrix, run, split, validate


class ChurnTest(unittest.TestCase):
    def setUp(self):
        self.rows = generate(seed=42, per_cohort=100)

    def test_seed_deterministic(self):
        self.assertEqual(self.rows, generate(seed=42, per_cohort=100))
        self.assertNotEqual(self.rows, generate(seed=43, per_cohort=100))

    def test_generation_size(self):
        self.assertEqual(len(self.rows), 800)
        validate(self.rows)

    def test_bad_generation(self):
        with self.assertRaises(ValueError):
            generate(per_cohort=0)

    def test_temporal_and_customer_isolation(self):
        train, test = split(self.rows)
        self.assertEqual((len(train), len(test)), (500, 300))
        self.assertLess(max(r["cohort"] for r in train), min(r["cohort"] for r in test))
        self.assertFalse({r["customer_id"] for r in train} & {r["customer_id"] for r in test})
        self.assertEqual((train, test), split(self.rows))

    def test_features_no_leakage(self):
        x, y = matrix(self.rows)
        self.assertEqual(x.shape, (800, len(FEATURES)))
        self.assertNotIn("churn_30d", FEATURES)
        self.assertNotIn("customer_id", FEATURES)
        self.assertNotIn("cohort", FEATURES)
        self.assertEqual(y[0], self.rows[0]["churn_30d"])

    def test_bad_duplicate(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate(self.rows + [self.rows[0]])

    def test_nan_rejected(self):
        bad = copy.deepcopy(self.rows)
        bad[0]["monthly_charge"] = float("nan")
        with self.assertRaisesRegex(ValueError, "invalid monthly_charge"):
            validate(bad)

    def test_bad_count(self):
        bad = copy.deepcopy(self.rows)
        bad[0]["support_calls_30d"] = -1
        with self.assertRaisesRegex(ValueError, "invalid support"):
            validate(bad)

    def test_label_rejected(self):
        bad = copy.deepcopy(self.rows)
        bad[0]["churn_30d"] = 2
        with self.assertRaisesRegex(ValueError, "binary"):
            validate(bad)

    def test_schema_rejected(self):
        bad = copy.deepcopy(self.rows)
        bad[0]["post_churn_status"] = 1
        with self.assertRaisesRegex(ValueError, "schema"):
            validate(bad)

    def test_invalid_cutoff(self):
        with self.assertRaisesRegex(ValueError, "cutoff"):
            split(self.rows, 8)

    def test_explanation_matches_model_probability(self):
        train, test = split(self.rows)
        x, y = matrix(train)
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(x, y)
        sample = matrix(test)[0][0]
        explanation = explain(model, sample)
        self.assertAlmostEqual(explanation["probability"], model.predict_proba([sample])[0, 1], places=12)
        self.assertAlmostEqual(explanation["log_odds"], explanation["intercept_log_odds"] +
                               sum(explanation["feature_log_odds"].values()), places=12)

    def test_eval_is_deterministic(self):
        a, b = run(42, 100), run(42, 100)
        self.assertEqual(a, b)
        self.assertEqual(a["baseline_dummy_prior"]["roc_auc"], .5)
        self.assertGreater(a["logistic_regression"]["roc_auc"], .5)
        for value in a["logistic_regression"].values():
            self.assertTrue(math.isfinite(value) and 0 <= value <= 1)


if __name__ == "__main__":
    unittest.main()
