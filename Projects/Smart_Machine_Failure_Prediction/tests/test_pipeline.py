"""
Unit and Integration Tests for Predictive Maintenance Pipeline
"""

import os
import warnings
import unittest
import numpy as np
import pandas as pd
import joblib

from sklearn.exceptions import InconsistentVersionWarning
from src.data_loader import load_data, get_feature_target_split, RAW_FEATURE_COLS, FAILURE_MODE_COLS
from src.features import FeatureEngineer
from src.model_utils import load_model

class TestPredictiveMaintenance(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.data_path = 'data/ai4i2020.csv'
        cls.model_path = 'model/predictive_maintenance_model.joblib'
        cls.metrics_path = 'model/model_metrics.json'
        cls.model = load_model(cls.model_path)

    def test_01_dataset_exists_and_valid(self):
        """Verify dataset file exists and has the expected shape and columns."""
        self.assertTrue(os.path.exists(self.data_path), "Dataset file missing.")
        df = load_data(self.data_path)
        self.assertEqual(df.shape[0], 10000, "Dataset should have exactly 10,000 rows.")
        self.assertIn('Machine failure', df.columns, "'Machine failure' target must exist.")

    def test_02_data_leakage_prevention(self):
        """Verify no failure modes or ID columns are passed into feature matrix."""
        df = load_data(self.data_path)
        X, y = get_feature_target_split(df)
        
        for col in FAILURE_MODE_COLS:
            self.assertNotIn(col, X.columns, f"Leakage violation: {col} found in features!")
        self.assertNotIn('UDI', X.columns, "Leakage violation: UDI found in features!")
        self.assertNotIn('Product ID', X.columns, "Leakage violation: Product ID found in features!")
        self.assertNotIn('Machine failure', X.columns, "Target found in features!")

        self.assertEqual(list(X.columns), RAW_FEATURE_COLS)

    def test_03_feature_engineer_transformer(self):
        """Verify FeatureEngineer transformer derives correct physical features."""
        fe = FeatureEngineer()
        sample = pd.DataFrame([{
            'Type': 'M',
            'Air temperature [K]': 300.0,
            'Process temperature [K]': 310.0,
            'Rotational speed [rpm]': 1500,
            'Torque [Nm]': 40.0,
            'Tool wear [min]': 50
        }])

        transformed = fe.transform(sample)
        self.assertIn('Temp_diff', transformed.columns)
        self.assertIn('Power', transformed.columns)
        self.assertIn('Overstrain', transformed.columns)

        self.assertAlmostEqual(transformed['Temp_diff'].iloc[0], 10.0)
        self.assertAlmostEqual(transformed['Power'].iloc[0], 60000.0)
        self.assertAlmostEqual(transformed['Overstrain'].iloc[0], 2000.0)

    def test_04_scenario_normal_operation(self):
        """Verify Scenario 1: Normal operation produces Normal (0) classification with low risk."""
        sample_normal = pd.DataFrame([{
            'Type': 'M',
            'Air temperature [K]': 298.1,
            'Process temperature [K]': 308.6,
            'Rotational speed [rpm]': 1550,
            'Torque [Nm]': 42.0,
            'Tool wear [min]': 10
        }])

        pred = self.model.predict(sample_normal)[0]
        prob_fail = self.model.predict_proba(sample_normal)[0][1]

        self.assertEqual(pred, 0, "Normal operating point should be predicted as 0.")
        self.assertLess(prob_fail, 0.20, f"Failure risk should be low (got {prob_fail:.2f}).")

    def test_05_scenario_heat_dissipation_failure(self):
        """Verify Scenario 2: Heat Dissipation Failure (ΔT < 8.6 K, Speed < 1380 rpm) produces Failure (1)."""
        sample_hdf = pd.DataFrame([{
            'Type': 'L',
            'Air temperature [K]': 302.3,
            'Process temperature [K]': 310.5,
            'Rotational speed [rpm]': 1320,
            'Torque [Nm]': 48.0,
            'Tool wear [min]': 120
        }])

        # Verify physics
        temp_diff = sample_hdf['Process temperature [K]'].iloc[0] - sample_hdf['Air temperature [K]'].iloc[0]
        self.assertLess(temp_diff, 8.6, "HDF requires ΔT < 8.6 K.")
        self.assertLess(sample_hdf['Rotational speed [rpm]'].iloc[0], 1380, "HDF requires Speed < 1380 rpm.")

        pred = self.model.predict(sample_hdf)[0]
        prob_fail = self.model.predict_proba(sample_hdf)[0][1]

        self.assertEqual(pred, 1, "HDF condition should be classified as Failure (1).")
        self.assertGreater(prob_fail, 0.70, f"HDF failure risk should be high (got {prob_fail:.2f}).")

    def test_06_scenario_power_failure_overload(self):
        """Verify Scenario 3: Power Overload (Power > 9000 W) produces Failure (1)."""
        sample_pwf = pd.DataFrame([{
            'Type': 'L',
            'Air temperature [K]': 298.4,
            'Process temperature [K]': 308.2,
            'Rotational speed [rpm]': 1280,
            'Torque [Nm]': 72.0,
            'Tool wear [min]': 50
        }])

        # Verify physics
        power_w = sample_pwf['Torque [Nm]'].iloc[0] * sample_pwf['Rotational speed [rpm]'].iloc[0] * (2 * np.pi / 60)
        self.assertGreater(power_w, 9000.0, "PWF overload requires Power > 9000 W.")

        pred = self.model.predict(sample_pwf)[0]
        prob_fail = self.model.predict_proba(sample_pwf)[0][1]

        self.assertEqual(pred, 1, "PWF overload condition should be classified as Failure (1).")
        self.assertGreater(prob_fail, 0.70, f"PWF failure risk should be high (got {prob_fail:.2f}).")

    def test_07_scenario_overstrain_failure(self):
        """Verify Scenario 4: Overstrain Failure (Wear * Torque > 11000 for L) produces Failure (1)."""
        sample_osf = pd.DataFrame([{
            'Type': 'L',
            'Air temperature [K]': 298.4,
            'Process temperature [K]': 308.3,
            'Rotational speed [rpm]': 1420,
            'Torque [Nm]': 62.0,
            'Tool wear [min]': 215
        }])

        # Verify physics
        overstrain = sample_osf['Tool wear [min]'].iloc[0] * sample_osf['Torque [Nm]'].iloc[0]
        self.assertGreater(overstrain, 11000.0, "OSF requires Overstrain > 11000 for Type L.")

        pred = self.model.predict(sample_osf)[0]
        prob_fail = self.model.predict_proba(sample_osf)[0][1]

        self.assertEqual(pred, 1, "OSF condition should be classified as Failure (1).")
        self.assertGreater(prob_fail, 0.70, f"OSF failure risk should be high (got {prob_fail:.2f}).")

    def test_08_model_metrics_file(self):
        """Verify model metrics JSON has been recorded accurately."""
        self.assertTrue(os.path.exists(self.metrics_path), "Metrics JSON missing.")
        import json
        with open(self.metrics_path, 'r', encoding='utf-8') as f:
            metrics = json.load(f)

        self.assertIn('accuracy', metrics)
        self.assertIn('precision', metrics)
        self.assertIn('recall', metrics)
        self.assertIn('f1_score', metrics)
        self.assertIn('roc_auc', metrics)

        self.assertGreater(metrics['accuracy'], 0.95)
        self.assertGreater(metrics['recall'], 0.75)
        self.assertGreater(metrics['f1_score'], 0.80)

    def test_09_model_loads_without_version_warning(self):
        """Verify saved model loads without scikit-learn version mismatch warnings."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            loaded = load_model(self.model_path)
            self.assertIsNotNone(loaded)
        version_warnings = [w for w in caught if issubclass(w.category, InconsistentVersionWarning)]
        self.assertEqual(
            len(version_warnings),
            0,
            f"Model loading produced version mismatch warnings: {[str(w.message) for w in version_warnings]}"
        )

if __name__ == '__main__':
    unittest.main()
