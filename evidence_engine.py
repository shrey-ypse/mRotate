import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple
import math

try:
    from scipy import stats
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


def classify_columns(df: pd.DataFrame) -> Dict[str, str]:
    """
    Classifies DataFrame columns into semantic statistical types:
    'constant', 'identifier', 'binary', 'categorical', 'numerical', 'datetime', 'text'
    """
    classifications = {}
    total_rows = len(df)

    for col in df.columns:
        series = df[col].dropna()
        unique_count = series.nunique()

        # 1. Constant columns (1 unique value)
        if unique_count <= 1:
            classifications[col] = "constant"
            continue

        # 2. Identifier columns (unique values close to row count and mostly string/id-like)
        if unique_count == total_rows and ("id" in col.lower() or "key" in col.lower() or "code" in col.lower()):
            classifications[col] = "identifier"
            continue

        # 3. Datetime columns
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            classifications[col] = "datetime"
            continue

        # 4. Binary columns (exactly 2 unique non-null values)
        if unique_count == 2:
            classifications[col] = "binary"
            continue

        # 5. Numerical columns
        if pd.api.types.is_numeric_dtype(df[col]):
            if unique_count < 10 and not pd.api.types.is_float_dtype(df[col]):
                # Low cardinality integers are treated as categorical/ordinal
                classifications[col] = "categorical"
            else:
                classifications[col] = "numerical"
            continue

        # 6. Categorical vs Text
        if unique_count < 30 or (total_rows > 0 and (unique_count / total_rows) < 0.2):
            classifications[col] = "categorical"
        else:
            classifications[col] = "text"

    return classifications


def compute_univariate_stats(df: pd.DataFrame, classifications: Dict[str, str]) -> Dict[str, Any]:
    """
    Computes single-variable summary statistics for all columns.
    """
    stats_dict = {}
    total_rows = len(df)

    for col, col_type in classifications.items():
        series = df[col]
        null_count = int(series.isnull().sum())
        valid_count = total_rows - null_count
        null_pct = round((null_count / total_rows * 100), 2) if total_rows > 0 else 0

        col_stat = {
            "type": col_type,
            "total_rows": total_rows,
            "valid_count": valid_count,
            "null_count": null_count,
            "null_pct": null_pct,
            "unique_count": int(series.nunique())
        }

        if col_type in ["numerical"] and valid_count > 0:
            clean_num = series.dropna().astype(float)
            mean_val = float(clean_num.mean())
            std_val = float(clean_num.std()) if len(clean_num) > 1 else 0.0
            median_val = float(clean_num.median())
            q25 = float(clean_num.quantile(0.25))
            q75 = float(clean_num.quantile(0.75))
            min_val = float(clean_num.min())
            max_val = float(clean_num.max())
            iqr = q75 - q25

            col_stat.update({
                "mean": round(mean_val, 4),
                "std": round(std_val, 4),
                "median": round(median_val, 4),
                "min": round(min_val, 4),
                "max": round(max_val, 4),
                "q25": round(q25, 4),
                "q75": round(q75, 4),
                "iqr": round(iqr, 4)
            })

        elif col_type in ["categorical", "binary"] and valid_count > 0:
            val_counts = series.value_counts(dropna=True)
            top_frequencies = {}
            for val, count in val_counts.head(8).items():
                pct = round((count / valid_count * 100), 2)
                top_frequencies[str(val)] = {"count": int(count), "pct": pct}

            mode_val = str(val_counts.index[0]) if len(val_counts) > 0 else "N/A"
            col_stat.update({
                "mode": mode_val,
                "frequencies": top_frequencies
            })

        stats_dict[col] = col_stat

    return stats_dict


def compute_bivariate_cross_tabulations(df: pd.DataFrame, classifications: Dict[str, str], max_pairs: int = 8) -> List[Dict[str, Any]]:
    """
    Computes cross-tabulations and Chi-Square tests of independence for Categorical/Binary pairs.
    """
    cat_cols = [c for c, t in classifications.items() if t in ["categorical", "binary"]]
    results = []
    
    if len(cat_cols) < 2:
        return results

    # Score pairs by cardinality to pick meaningful comparisons (e.g. binary outcome vs categories)
    scored_pairs = []
    for i in range(len(cat_cols)):
        for j in range(i + 1, len(cat_cols)):
            col1 = cat_cols[i]
            col2 = cat_cols[j]
            # Prioritize pairs where at least one is binary (e.g. Attrition, Fraud, Churn, Converted)
            priority = 10 if (classifications[col1] == "binary" or classifications[col2] == "binary") else 1
            scored_pairs.append((priority, col1, col2))

    scored_pairs.sort(key=lambda x: x[0], reverse=True)
    selected_pairs = scored_pairs[:max_pairs]

    for _, col1, col2 in selected_pairs:
        # Build contingency table
        ct = pd.crosstab(df[col1], df[col2], margins=False)
        if ct.shape[0] < 2 or ct.shape[1] < 2:
            continue

        # Row-level percentages
        ct_pct = pd.crosstab(df[col1], df[col2], normalize='index') * 100

        # Perform Chi-Square test
        chi2_stat = None
        p_val = None
        dof = None
        is_significant = False

        if SCIPY_AVAILABLE:
            try:
                res = stats.chi2_contingency(ct)
                chi2_stat = round(float(res.statistic), 4)
                p_val = float(res.pvalue)
                dof = int(res.dof)
                is_significant = (p_val < 0.05)
            except Exception:
                pass

        # Convert contingency table to structured dictionary
        breakdown = []
        for row_val in ct.index:
            row_dict = {"group": str(row_val), "total_N": int(ct.loc[row_val].sum()), "categories": {}}
            for col_val in ct.columns:
                count = int(ct.loc[row_val, col_val])
                pct = round(float(ct_pct.loc[row_val, col_val]), 2)
                row_dict["categories"][str(col_val)] = {"count": count, "rate_pct": pct}
            breakdown.append(row_dict)

        results.append({
            "var1": col1,
            "var2": col2,
            "chi2": chi2_stat,
            "p_value": p_val,
            "dof": dof,
            "significant_at_05": is_significant,
            "breakdown": breakdown
        })

    return results


def compute_group_comparisons(df: pd.DataFrame, classifications: Dict[str, str], max_pairs: int = 8) -> List[Dict[str, Any]]:
    """
    Computes group-level numeric statistics (means, medians) and two-sample t-tests / ANOVA for Category x Numeric pairs.
    """
    cat_cols = [c for c, t in classifications.items() if t in ["categorical", "binary"]]
    num_cols = [c for c, t in classifications.items() if t == "numerical"]
    results = []

    if not cat_cols or not num_cols:
        return results

    pair_count = 0
    for cat in cat_cols:
        for num in num_cols:
            if pair_count >= max_pairs:
                break

            sub_df = df[[cat, num]].dropna()
            groups = sub_df.groupby(cat)[num]
            group_stats = []
            group_arrays = []

            for g_name, g_vals in groups:
                if len(g_vals) >= 2:
                    group_stats.append({
                        "group": str(g_name),
                        "N": len(g_vals),
                        "mean": round(float(g_vals.mean()), 3),
                        "median": round(float(g_vals.median()), 3),
                        "std": round(float(g_vals.std()), 3)
                    })
                    group_arrays.append(g_vals.values)

            if len(group_stats) < 2:
                continue

            test_name = None
            stat_val = None
            p_val = None

            if SCIPY_AVAILABLE and len(group_arrays) == 2:
                test_name = "Two-Sample t-test"
                try:
                    t_res = stats.ttest_ind(group_arrays[0], group_arrays[1], equal_var=False)
                    stat_val = round(float(t_res.statistic), 4)
                    p_val = float(t_res.pvalue)
                except Exception:
                    pass
            elif SCIPY_AVAILABLE and len(group_arrays) > 2:
                test_name = "One-Way ANOVA"
                try:
                    f_res = stats.f_oneway(*group_arrays)
                    stat_val = round(float(f_res.statistic), 4)
                    p_val = float(f_res.pvalue)
                except Exception:
                    pass

            results.append({
                "group_var": cat,
                "numeric_var": num,
                "test_name": test_name,
                "test_statistic": stat_val,
                "p_value": p_val,
                "significant_at_05": (p_val < 0.05) if p_val is not None else None,
                "group_breakdown": group_stats
            })
            pair_count += 1

    return results


def compute_correlations(df: pd.DataFrame, classifications: Dict[str, str], max_pairs: int = 6) -> List[Dict[str, Any]]:
    """
    Computes Pearson correlation coefficients and p-values for pairs of numeric variables.
    """
    num_cols = [c for c, t in classifications.items() if t == "numerical"]
    results = []

    if len(num_cols) < 2:
        return results

    corr_candidates = []
    for i in range(len(num_cols)):
        for j in range(i + 1, len(num_cols)):
            col1 = num_cols[i]
            col2 = num_cols[j]
            valid_df = df[[col1, col2]].dropna()
            if len(valid_df) > 5:
                r = valid_df[col1].corr(valid_df[col2])
                if not math.isnan(r):
                    corr_candidates.append((abs(r), r, col1, col2, len(valid_df)))

    # Sort by absolute correlation strength
    corr_candidates.sort(key=lambda x: x[0], reverse=True)

    for _, r_val, col1, col2, n_pts in corr_candidates[:max_pairs]:
        p_val = None
        if SCIPY_AVAILABLE:
            try:
                res = stats.pearsonr(df[col1].dropna(), df[col2].dropna())
                p_val = float(res.pvalue)
            except Exception:
                pass

        results.append({
            "var1": col1,
            "var2": col2,
            "pearson_r": round(float(r_val), 4),
            "N": n_pts,
            "p_value": p_val,
            "significant_at_05": (p_val < 0.05) if p_val is not None else None
        })

    return results


def build_evidence_package(df: pd.DataFrame) -> Tuple[Dict[str, Any], str]:
    """
    Master function: Executes deterministic analytics on the full cleaned DataFrame.
    Returns:
    1. raw_dict: Detailed dictionary for programmatic validation lookups.
    2. markdown_package: Token-efficient, highly structured text to pass to LLM agents.
    """
    classifications = classify_columns(df)
    univariate = compute_univariate_stats(df, classifications)
    crosstabs = compute_bivariate_cross_tabulations(df, classifications)
    group_comps = compute_group_comparisons(df, classifications)
    corrs = compute_correlations(df, classifications)

    raw_dict = {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "classifications": classifications,
        "univariate_stats": univariate,
        "crosstabs": crosstabs,
        "group_comparisons": group_comps,
        "correlations": corrs
    }

    # Format Markdown package for LLMs
    lines = []
    lines.append("### 📊 DETERMINISTIC STATISTICAL EVIDENCE PACKAGE (FULL DATASET)")
    lines.append(f"- **Population Size:** {len(df):,} rows | **Columns:** {len(df.columns)}")
    lines.append(f"- **Column Types:** {', '.join([f'{k} ({v})' for k, v in classifications.items()])}\n")

    # 1. Key Univariate Highlights
    lines.append("#### 1. Univariate Distributions & Modes:")
    for col, data in univariate.items():
        if data["type"] == "numerical":
            lines.append(f"- **{col}** (Numeric): Mean={data.get('mean')}, Median={data.get('median')}, Std={data.get('std')}, Range=[{data.get('min')} to {data.get('max')}]")
        elif data["type"] in ["categorical", "binary"] and "frequencies" in data:
            freq_str = ", ".join([f"{k}: {v['count']} ({v['pct']}%)" for k, v in list(data["frequencies"].items())[:5]])
            lines.append(f"- **{col}** ({data['type'].capitalize()}): Mode='{data.get('mode')}' | Breakdown: [{freq_str}]")

    # 2. Cross-Tabulations & Chi-Square Tests
    if crosstabs:
        lines.append("\n#### 2. Categorical Cross-Tabulations (Contingency & Association Tests):")
        for ct in crosstabs:
            sig_str = f"(χ²={ct['chi2']}, p={ct['p_value']:.4e} {'[Statistically Significant p<0.05]' if ct['significant_at_05'] else '[Not Significant]'})" if ct['chi2'] is not None else ""
            lines.append(f"**Relationship: `{ct['var1']}` × `{ct['var2']}`** {sig_str}")
            for b in ct["breakdown"]:
                cat_rates = ", ".join([f"{k}: N={v['count']} ({v['rate_pct']}%)" for k, v in b["categories"].items()])
                lines.append(f"  * `{b['group']}` (Total N={b['total_N']}) → {cat_rates}")

    # 3. Group Numeric Comparisons
    if group_comps:
        lines.append("\n#### 3. Group-Level Numerical Differences (Means & Hypothesis Tests):")
        for gc in group_comps:
            test_info = f"({gc['test_name']}: Stat={gc['test_statistic']}, p={gc['p_value']:.4e})" if gc['test_statistic'] is not None else ""
            lines.append(f"**Group Comparison: `{gc['numeric_var']}` grouped by `{gc['group_var']}`** {test_info}")
            for gb in gc["group_breakdown"]:
                lines.append(f"  * `{gb['group']}`: N={gb['N']}, Mean={gb['mean']}, Median={gb['median']}, Std={gb['std']}")

    # 4. Correlations
    if corrs:
        lines.append("\n#### 4. Significant Numerical Correlations (Pearson r):")
        for cr in corrs:
            p_str = f", p={cr['p_value']:.4e}" if cr['p_value'] is not None else ""
            lines.append(f"- **`{cr['var1']}` vs `{cr['var2']}`**: r = {cr['pearson_r']} (N={cr['N']}{p_str})")

    lines.append("\n*Note: All figures above are deterministically computed on the full population dataset. AI agents must cite these exact numbers without fabricating counts or rates.*")

    return raw_dict, "\n".join(lines)
