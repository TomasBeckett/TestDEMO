from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from backend.fraud.isolation_forest import FraudIsolationForest
from backend.services.ml_service import predict_fraud_transaction, predict_transaction
from backend.services.model_thresholds import select_f1_threshold


class _FixedAMLModel:
    classes_ = np.array([0, 1])
    decision_threshold_ = 0.7

    def predict_proba(self, _features):
        return np.tile([0.4, 0.6], (len(_features), 1))


class _FixedFraudModel(FraudIsolationForest):
    def __init__(self):
        super().__init__()
        self.decision_threshold_ = 0.7

    def predict_risk_scores(self, features):
        return np.full(len(features), 0.6)


class ModelThresholdTests(unittest.TestCase):
    def test_selects_threshold_maximizing_validation_f1(self):
        threshold = select_f1_threshold(
            [0, 0, 1, 1],
            [0.1, 0.4, 0.35, 0.8],
        )

        self.assertEqual(threshold, 0.35)

    def test_rejects_validation_without_both_classes(self):
        with self.assertRaisesRegex(ValueError, "NORMAL dan SUSPICIOUS"):
            select_f1_threshold([0, 0], [0.1, 0.2])

    def test_aml_inference_uses_saved_threshold_unless_overridden(self):
        with patch("backend.services.ml_service.get_model", return_value=(_FixedAMLModel(), None)):
            default_result, default_status = predict_transaction({})
            custom_result, custom_status = predict_transaction({"threshold": 0.5})

        self.assertEqual(default_status, 200)
        self.assertEqual(default_result["threshold"], 0.7)
        self.assertEqual(default_result["prediction"], "NORMAL")
        self.assertEqual(custom_status, 200)
        self.assertEqual(custom_result["prediction"], "SUSPICIOUS")

    def test_fraud_inference_uses_saved_threshold_unless_overridden(self):
        model = _FixedFraudModel()
        with patch("backend.services.ml_service.get_fraud_model", return_value=(model, None)):
            default_result, default_status = predict_fraud_transaction({})
            custom_result, custom_status = predict_fraud_transaction({"threshold": 0.5})

        self.assertEqual(default_status, 200)
        self.assertEqual(default_result["threshold"], 0.7)
        self.assertEqual(default_result["prediction"], "NORMAL")
        self.assertEqual(custom_status, 200)
        self.assertEqual(custom_result["prediction"], "SUSPICIOUS")


if __name__ == "__main__":
    unittest.main()
