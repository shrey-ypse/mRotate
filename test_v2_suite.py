import unittest
import pandas as pd
import numpy as np
import os
import json
from chat_agent import DataChatAgent
import benchmark_suite

class TestV2Suite(unittest.TestCase):

    def test_chat_agent_init(self):
        agent = DataChatAgent()
        self.assertIsNotNone(agent.system_prompt)
        self.assertIn("DETERMINISTIC STATISTICAL EVIDENCE PACKAGE", agent.system_prompt)

    def test_benchmark_suite_generation(self):
        fin_df = benchmark_suite.generate_finance_dataset(100)
        self.assertEqual(len(fin_df), 100)
        self.assertIn("IsFraud", fin_df.columns)
        self.assertIn("Amount", fin_df.columns)

        ret_df = benchmark_suite.generate_retail_dataset(100)
        self.assertEqual(len(ret_df), 100)
        self.assertIn("UnitPrice", ret_df.columns)

        health_df = benchmark_suite.generate_healthcare_dataset(100)
        self.assertEqual(len(health_df), 100)
        self.assertIn("Readmitted", health_df.columns)

        hr_df = benchmark_suite.generate_hr_dataset(100)
        self.assertEqual(len(hr_df), 100)
        self.assertIn("Attrition", hr_df.columns)

        log_df = benchmark_suite.generate_logistics_dataset(100)
        self.assertEqual(len(log_df), 100)
        self.assertIn("IsDelayed", log_df.columns)

    def test_run_benchmarks_end_to_end(self):
        results = benchmark_suite.run_cross_domain_benchmarks()
        self.assertEqual(len(results), 5)
        self.assertIn("Finance & Fraud Detection", results)
        self.assertIn("Retail & E-commerce", results)
        self.assertIn("Healthcare & Clinical", results)
        self.assertIn("HR Analytics & Attrition", results)
        self.assertIn("Logistics & Supply Chain", results)

        # Check generated files
        self.assertTrue(os.path.exists("benchmark_report.json"))
        self.assertTrue(os.path.exists("benchmark_report.md"))

        with open("benchmark_report.json", "r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertIn("Finance & Fraud Detection", data)
        self.assertGreater(data["Finance & Fraud Detection"]["rows"], 0)

if __name__ == "__main__":
    unittest.main()
