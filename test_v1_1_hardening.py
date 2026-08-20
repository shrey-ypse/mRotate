import unittest
import pandas as pd
import numpy as np
import os
import json
import evidence_engine
import guardrails
import utils

class TestV11Hardening(unittest.TestCase):

    def setUp(self):
        # Create synthetic dataset with known statistical relationships
        np.random.seed(42)
        n = 1470

        # OverTime: 416 Yes, 1054 No
        overtime = ['Yes'] * 416 + ['No'] * 1054
        # Target Attrition: 127/416 Yes (30.53%), 110/1054 No (10.44%)
        attrition_yes_ot = ['Yes'] * 127 + ['No'] * (416 - 127)
        attrition_no_ot = ['Yes'] * 110 + ['No'] * (1054 - 110)
        attrition = attrition_yes_ot + attrition_no_ot

        self.df = pd.DataFrame({
            "EmployeeCount": [1] * n,  # Constant
            "Over18": ["Y"] * n,       # Constant
            "StandardHours": [80] * n,  # Constant
            "Age": np.random.normal(36, 9, n).astype(int),
            "MonthlyIncome": np.random.normal(6500, 4000, n),
            "OverTime": overtime,
            "Attrition": attrition,
            "Department": np.random.choice(["Sales", "R&D", "HR"], n)
        })

    def test_classify_columns(self):
        types = evidence_engine.classify_columns(self.df)
        self.assertEqual(types["EmployeeCount"], "constant")
        self.assertEqual(types["Over18"], "constant")
        self.assertEqual(types["StandardHours"], "constant")
        self.assertEqual(types["OverTime"], "binary")
        self.assertEqual(types["Attrition"], "binary")
        self.assertEqual(types["Age"], "numerical")

    def test_evidence_package_crosstab_and_chi2(self):
        raw_ev, md_pkg = evidence_engine.build_evidence_package(self.df)
        self.assertIn("crosstabs", raw_ev)
        
        # Locate OverTime x Attrition crosstab
        ot_ct = None
        for ct in raw_ev["crosstabs"]:
            if (ct["var1"] == "OverTime" and ct["var2"] == "Attrition") or (ct["var1"] == "Attrition" and ct["var2"] == "OverTime"):
                ot_ct = ct
                break
                
        self.assertIsNotNone(ot_ct)
        self.assertTrue(ot_ct["significant_at_05"])
        # Check rates
        breakdown = {b["group"]: b for b in ot_ct["breakdown"]}
        if "Yes" in breakdown:
            yes_group = breakdown["Yes"]
            self.assertEqual(yes_group["total_N"], 416)
            self.assertAlmostEqual(yes_group["categories"]["Yes"]["rate_pct"], 30.53, delta=0.1)

    def test_causal_language_guard(self):
        text = "Working overtime causes severe attrition and drives employee turnover."
        audit = guardrails.CausalLanguageGuard.audit_text(text)
        self.assertTrue(audit["has_causal_overreach"])
        self.assertGreater(len(audit["violations_found"]), 0)
        self.assertIn("is associated with", audit["softened_text"])

    def test_claim_evaluation_supported(self):
        raw_ev, _ = evidence_engine.build_evidence_package(self.df)
        claim = {
            "title": "Overtime Attrition Pattern",
            "finding": "Employees with OverTime exhibit a higher observed rate of Attrition.",
            "statistical_support": "OverTime Yes shows 30.5% attrition vs 10.4% in OverTime No."
        }
        ev = guardrails.ClaimEvaluator.evaluate_claim_evidence(claim, raw_ev)
        self.assertEqual(ev["status"], "SUPPORTED")
        self.assertEqual(ev["strength"], "STRONG")

    def test_claim_evaluation_causal_downgrade(self):
        raw_ev, _ = evidence_engine.build_evidence_package(self.df)
        claim = {
            "title": "Overtime Causes Attrition",
            "finding": "OverTime causes higher Attrition across all employees.",
            "statistical_support": "OverTime Yes causes 30.5% attrition."
        }
        ev = guardrails.ClaimEvaluator.evaluate_claim_evidence(claim, raw_ev)
        # Should be downgraded to HYPOTHESIS because causal word 'causes' was used
        self.assertEqual(ev["status"], "HYPOTHESIS")
        self.assertTrue(ev["causal_audit"]["has_causal_overreach"])

    def test_compute_dataset_diff_audit(self):
        cleaned_df = self.df.drop(columns=["EmployeeCount", "Over18", "StandardHours"])
        audit = utils.compute_dataset_diff_audit(self.df, cleaned_df)
        self.assertEqual(audit["raw_shape"], (1470, 8))
        self.assertEqual(audit["clean_shape"], (1470, 5))
        self.assertEqual(len(audit["cols_removed"]), 3)
        self.assertIn("EmployeeCount", audit["cols_removed"])

if __name__ == "__main__":
    unittest.main()
