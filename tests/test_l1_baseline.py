"""Selection boundaries and a valid intercept-only L1 classifier."""
import unittest
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning

from baseline import FEATURES
from l1_baseline import build_pipeline, select_candidate


class L1BaselineBoundaryTests(unittest.TestCase):
    def test_exact_cv_ties_use_lowest_candidate_index_not_input_order(self):
        rows = [{"candidate_index": 3, "C": 0.003, "mean_cv_log_loss": 0.5},
                {"candidate_index": 1, "C": 0.0003, "mean_cv_log_loss": 0.5},
                {"candidate_index": 0, "C": 0.0001, "mean_cv_log_loss": 0.6}]
        self.assertEqual(select_candidate(rows)["candidate_index"], 1)

    def test_nonfinite_candidate_is_not_silently_ignored(self):
        for invalid in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                select_candidate([{"candidate_index": 0, "mean_cv_log_loss": 0.5},
                                  {"candidate_index": 1, "mean_cv_log_loss": invalid}])

    def test_all_zero_l1_coefficients_are_a_valid_intercept_only_predictor(self):
        row = {name: 1.0 for name in FEATURES if name != "target"}
        row["target"] = "bowl"
        X = [dict(row) for _ in range(8)]
        y = [0, 1, 0, 1, 0, 1, 0, 1]
        model = build_pipeline(0.0001, {"solver": "saga", "l1_ratio": 1.0,
                                      "random_state": 5644, "max_iter": 50000, "tol": 1e-8})
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            warnings.simplefilter("error", RuntimeWarning)
            model.fit(X, y)
        clf = model.named_steps["logistic"]
        np.testing.assert_array_equal(clf.coef_, np.zeros_like(clf.coef_))
        expected = 1.0 / (1.0 + np.exp(-clf.intercept_[0]))
        np.testing.assert_allclose(model.predict_proba(X)[:, 1], expected, rtol=0, atol=1e-15)
        self.assertTrue(0 < expected < 1)


if __name__ == "__main__":
    unittest.main()
