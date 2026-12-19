"""
Unit Tests for Iris Classification System
"""

import unittest
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)
from ml_engine import IrisMLEngine


class TestIrisMLSystem(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = IrisMLEngine()

    def test_dataset_loaded_properly(self):
        self.assertEqual(self.engine.df.shape, (150, 6))
        self.assertEqual(len(self.engine.target_names), 3)
        self.assertEqual(len(self.engine.feature_names), 4)

    def test_train_test_split(self):
        self.assertEqual(len(self.engine.X_train), 120)
        self.assertEqual(len(self.engine.X_test), 30)

    def test_model_metrics_and_roc_auc(self):
        for name, res in self.engine.evaluation_results.items():
            self.assertGreaterEqual(res["accuracy"], 0.90)
            self.assertGreaterEqual(res["roc_auc"], 0.95)
            self.assertIn("log_loss", res)

    def test_prediction_and_consensus(self):
        pred = self.engine.predict_sample(5.1, 3.5, 1.4, 0.2, "Random Forest")
        self.assertEqual(pred["species_name"], "Iris Setosa")
        self.assertGreaterEqual(pred["confidence"], 90.0)
        self.assertEqual(len(pred["consensus"]), 5)

    def test_eight_diagrams_and_exports_exist(self):
        viz_dir = os.path.join(BASE_DIR, "visualizations")
        expected = [
            "feature_distributions.png",
            "correlation_heatmap.png",
            "decision_tree_architecture.png",
            "model_benchmarking.png",
            "confusion_matrices.png",
            "feature_importance.png",
            "decision_boundaries_2d.png",
            "roc_curves.png",
            "metrics_summary.csv",
            "metrics_summary.json"
        ]
        for fname in expected:
            fpath = os.path.join(viz_dir, fname)
            self.assertTrue(os.path.exists(fpath), f"Missing output file: {fname}")
            self.assertGreater(os.path.getsize(fpath), 200)


if __name__ == "__main__":
    unittest.main()
