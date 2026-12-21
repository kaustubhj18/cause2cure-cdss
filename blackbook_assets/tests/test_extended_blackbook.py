import os, sys, unittest, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import HTTPException
from pydantic import ValidationError
import pandas as pd
import numpy as np

from api import (
    PatientInput, CausalPatientRequest, CausalCounterfactualRequest, TreatmentRequest,
    predict, counterfactual, causal_ate, causal_cate, causal_counterfactual,
    causal_recommendation, causal_refutation, to_array
)
from retrain_engine import evaluate_champion_challenger
from causal import DRUGS, causal_adjustment_features

DEMO = {
    'age': 57.0, 'gender': 1, 'bmi': 26.5,
    'hba1c_v1': 7.4, 'glucose_v1': 195.0, 'bp_v1': 132.0,
    'metformin_v1': 1, 'sulfonylurea_v1': 0, 'dpp4_v1': 0, 'sglt2_v1': 0, 'insulin_v1': 0,
    'adherence': 0, 'diet': 0, 'exercise': 0
}

class ExtendedBlackbookTests(unittest.TestCase):
    def test_input_validation_bounds(self):
        # Invalid BMI (>100)
        with self.assertRaises(ValidationError):
            PatientInput(**{**DEMO, 'bmi': 150.0})
        # Invalid HbA1c (<=0)
        with self.assertRaises(ValidationError):
            PatientInput(**{**DEMO, 'hba1c_v1': 0})
        # Invalid drug code (>3)
        with self.assertRaises(ValidationError):
            PatientInput(**{**DEMO, 'metformin_v1': 5})

    def test_leakage_assertion_features(self):
        # Verify no post-treatment leakage in adjustment features
        for d in DRUGS:
            adj = causal_adjustment_features(d)
            for f in adj:
                self.assertFalse(f.endswith('_v2') or f.endswith('_v3'))

    def test_predict_endpoint(self):
        p = PatientInput(**DEMO)
        res = predict(p, persist=False)
        self.assertIn('label', res)
        self.assertIn('confidence', res)
        self.assertIn('cluster', res)

    def test_counterfactual_endpoint(self):
        p = PatientInput(**DEMO)
        res = counterfactual(p)
        self.assertEqual(len(res['scenarios']), 3)

    def test_causal_endpoints(self):
        for d in DRUGS:
            ate_res = causal_ate(TreatmentRequest(treatment=d))
            self.assertIn('ate_estimate', ate_res)
            cate_res = causal_cate(CausalPatientRequest(**DEMO, treatment=d))
            self.assertIn('patient_cate', cate_res)
            cc_res = causal_counterfactual(CausalCounterfactualRequest(**DEMO, treatment=d, alternative_state=1))
            self.assertIn('estimated_effect', cc_res)

    def test_retrain_gate_accept_and_reject(self):
        champ = {'roc_auc': 0.7341, 'precision': 0.5286, 'recall': 0.5502}
        
        # Candidate 1: Better AUC -> Accept
        cand1 = {'roc_auc': 0.7360, 'precision': 0.5300, 'recall': 0.5500}
        promoted, reason = evaluate_champion_challenger(champ, cand1)
        self.assertTrue(promoted)
        
        # Candidate 2: Significant drop in AUC (>0.015) -> Reject
        cand2 = {'roc_auc': 0.7100, 'precision': 0.5200, 'recall': 0.5400}
        promoted, reason = evaluate_champion_challenger(champ, cand2)
        self.assertFalse(promoted)
        self.assertIn('Rejected', reason)

if __name__ == '__main__':
    unittest.main()

