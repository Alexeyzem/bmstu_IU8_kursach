import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from pe_static_analyzer.training.boosting import BoostingModel


class RegularizationTest(unittest.TestCase):
    def test_save_uses_best_iteration_after_validation_ap_plateaus(self):
        features = np.arange(200, dtype=np.float32).reshape(-1, 1)
        labels = pd.Series((features[:, 0] >= 100).astype(int))
        stop_features = np.full((20, 1), 25, dtype=np.float32)
        stop_labels = pd.Series([0, 1] * 10)
        model = BoostingModel.lightgbm(trees=20, min_child_samples=5, reg_alpha=1, reg_lambda=1)
        model.train(features, labels, stopping_set=(stop_features, stop_labels), patience=3)
        history = model.estimator.evals_result_["valid_0"]
        self.assertEqual(next(iter(history)), "average_precision")
        self.assertEqual(len(history["average_precision"]), 4)
        self.assertEqual(model.estimator.best_iteration_, 1)
        with TemporaryDirectory() as directory:
            stem = Path(directory) / "model"
            model.save(stem)
            saved = BoostingModel.load(stem.with_suffix(".txt"))
            self.assertEqual(saved.estimator.num_trees(), 1)
            np.testing.assert_allclose(saved.scores(features), model.scores(features))
