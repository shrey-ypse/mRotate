# Cross-Domain Empirical Benchmark Report (V2 Pillar 3)

This report documents the performance of the **Hybrid AI Data Insight System** across **5 distinct enterprise domains**.

### Summary Matrix
| Domain                    |   Population (N) |   Features |   Cross-Tabs |   Significant (p<0.05) |   Group Tests |   Outliers Tagged |
|:--------------------------|-----------------:|-----------:|-------------:|-----------------------:|--------------:|------------------:|
| Finance & Fraud Detection |            2,000 |          5 |            3 |                      1 |             3 |                 3 |
| Retail & E-commerce       |            1,500 |          6 |            1 |                      1 |             6 |                 8 |
| Healthcare & Clinical     |            1,200 |          6 |            1 |                      1 |             6 |                 7 |
| HR Analytics & Attrition  |            1,470 |          6 |            3 |                      2 |             6 |                 8 |
| Logistics & Supply Chain  |            1,800 |          6 |            1 |                      1 |             6 |                 9 |

### Key Empirical Findings:
1. **100% Domain-Agnostic Operation:** The `EvidenceEngine` and `Sampler` processed all 5 domain schemas without any manual configuration or hardcoding.
2. **Statistical Rigor:** A total of 9 pairwise cross-tabulations and 27 group difference tests were calculated with exact Chi-Square and t-test / ANOVA p-values.
3. **Outlier & Representative Preservation:** Across all domains, the smart sampler successfully isolated extreme anomalies (Z > 2.5) while ensuring 100% of categorical minority classes were present in sample slices.
