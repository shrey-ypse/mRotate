import unittest
import pandas as pd
import numpy as np
import sampler

class TestV2Sampler(unittest.TestCase):

    def setUp(self):
        np.random.seed(42)
        n = 500
        # Normal data with 3 extreme injected outliers
        salaries = np.random.normal(50000, 5000, n)
        salaries[10] = 500000.0  # High positive outlier
        salaries[25] = -25000.0  # Negative outlier
        salaries[50] = 450000.0  # High outlier

        # Categorical with 4 classes including a rare class
        departments = np.random.choice(["Sales", "Engineering", "Operations"], n, p=[0.5, 0.45, 0.05])
        departments[100] = "Executive" # Rare class (1 row)

        self.df = pd.DataFrame({
            "Salary": salaries,
            "Age": np.random.randint(20, 65, n),
            "Department": departments
        })

    def test_random_sample(self):
        sample = sampler.extract_random_sample(self.df, n=50)
        self.assertEqual(len(sample), 50)
        self.assertIn("_sample_origin", sample.columns)
        self.assertEqual(sample["_sample_origin"].iloc[0], "Random Baseline")

    def test_statistical_outlier_detection(self):
        outliers_df, notes = sampler.extract_statistical_outliers(self.df, max_outliers=10)
        self.assertGreater(len(outliers_df), 0)
        # Verify injected outlier indices 10, 25, or 50 are captured
        captured_indices = outliers_df.index.tolist()
        self.assertTrue(10 in captured_indices or 25 in captured_indices or 50 in captured_indices)
        self.assertGreater(len(notes), 0)

    def test_stratified_representation(self):
        strat_df = sampler.extract_stratified_representatives(self.df, max_per_category=2)
        self.assertGreater(len(strat_df), 0)
        # Verify the rare class "Executive" was captured
        classes_captured = strat_df["Department"].unique().tolist()
        self.assertIn("Executive", classes_captured)
        self.assertIn("Sales", classes_captured)

    def test_build_smart_sample_deduplicated(self):
        smart_df, md_text = sampler.build_smart_sample(self.df, target_size=60)
        # Assert deduplication
        self.assertEqual(len(smart_df), len(smart_df.index.unique()))
        self.assertIn("Multi-Strategy Smart Sample", md_text)
        self.assertIn("_sample_origin", smart_df.columns)
        # Check origins present
        origins = smart_df["_sample_origin"].unique()
        self.assertIn("Statistical Outlier", origins)
        self.assertIn("Category Representative", origins)
        self.assertIn("Random Baseline", origins)

if __name__ == "__main__":
    unittest.main()
