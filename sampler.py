import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple

def extract_random_sample(df: pd.DataFrame, n: int = 50, seed: int = 42) -> pd.DataFrame:
    """
    Extracts a uniform random sample of up to `n` rows without replacement.
    """
    total_rows = len(df)
    if total_rows <= n:
        sample_df = df.copy()
    else:
        sample_df = df.sample(n=n, random_state=seed)
    
    sample_df["_sample_origin"] = "Random Baseline"
    return sample_df

def extract_statistical_outliers(df: pd.DataFrame, max_outliers: int = 10) -> Tuple[pd.DataFrame, List[str]]:
    """
    Detects statistical outliers across numerical columns using Z-scores (|Z| > 2.5)
    and IQR bounds (Q1 - 1.5*IQR, Q3 + 1.5*IQR).
    Returns outlier rows DataFrame and human-readable annotation list.
    """
    outlier_indices = set()
    outlier_annotations = {}

    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 5]

    for col in numeric_cols:
        series = df[col].dropna()
        if len(series) < 10:
            continue

        # 1. Z-Score Check
        mean_val = series.mean()
        std_val = series.std()
        if std_val > 0:
            z_scores = (series - mean_val).abs() / std_val
            high_z = z_scores[z_scores > 2.5]
            for idx, z in high_z.head(3).items():
                outlier_indices.add(idx)
                val = df.loc[idx, col]
                outlier_annotations[idx] = f"Outlier in `{col}`={val} (Z-Score={z:.2f})"

        # 2. IQR Check
        q25 = series.quantile(0.25)
        q75 = series.quantile(0.75)
        iqr = q75 - q25
        if iqr > 0:
            lower_bound = q25 - 1.5 * iqr
            upper_bound = q75 + 1.5 * iqr
            iqr_outliers = series[(series < lower_bound) | (series > upper_bound)]
            for idx, val in iqr_outliers.head(3).items():
                outlier_indices.add(idx)
                if idx not in outlier_annotations:
                    outlier_annotations[idx] = f"IQR Boundary Outlier in `{col}`={val}"

    if not outlier_indices:
        empty_df = pd.DataFrame(columns=list(df.columns) + ["_sample_origin", "_outlier_note"])
        return empty_df, []

    selected_indices = list(outlier_indices)[:max_outliers]
    outlier_df = df.loc[selected_indices].copy()
    outlier_df["_sample_origin"] = "Statistical Outlier"
    outlier_df["_outlier_note"] = outlier_df.index.map(lambda i: outlier_annotations.get(i, "Outlier"))

    notes = [outlier_annotations[i] for i in selected_indices if i in outlier_annotations]
    return outlier_df, notes

def extract_stratified_representatives(df: pd.DataFrame, max_per_category: int = 2) -> pd.DataFrame:
    """
    Extracts representative sample rows across categorical/binary variables
    to guarantee minority classes are represented in the sample slice.
    """
    rep_indices = set()
    total_rows = len(df)

    cat_cols = [
        c for c in df.columns 
        if (df[c].nunique() >= 2 and df[c].nunique() <= 15) and (not pd.api.types.is_float_dtype(df[c]))
    ]

    for col in cat_cols[:4]: # Limit to top 4 categorical columns to avoid over-sampling
        grouped = df.groupby(col, observed=True)
        for cat_val, group in grouped:
            samples = group.head(max_per_category).index.tolist()
            for s_idx in samples:
                rep_indices.add(s_idx)

    if not rep_indices:
        empty_df = pd.DataFrame(columns=list(df.columns) + ["_sample_origin"])
        return empty_df

    rep_df = df.loc[list(rep_indices)].copy()
    rep_df["_sample_origin"] = "Category Representative"
    return rep_df

def build_smart_sample(df: pd.DataFrame, target_size: int = 60) -> Tuple[pd.DataFrame, str]:
    """
    Master function: Combines Uniform Random, Statistical Outlier, and Stratified Representative slices.
    Deduplicates and returns:
    1. smart_sample_df: Clean DataFrame with `_sample_origin` annotations.
    2. smart_sample_markdown: Formatted Markdown string with callout badges for LLM prompt context.
    """
    total_rows = len(df)

    if total_rows <= target_size:
        full_df = df.copy()
        full_df["_sample_origin"] = "Full Population"
        md_table = full_df.to_markdown(index=False)
        return full_df, f"#### Full Population Preview ({total_rows} rows):\n{md_table}"

    # 1. Extract Outliers
    outlier_df, outlier_notes = extract_statistical_outliers(df, max_outliers=10)

    # 2. Extract Stratified Representatives
    strat_df = extract_stratified_representatives(df, max_per_category=2)

    # 3. Extract Random Baseline (remaining budget)
    existing_count = len(outlier_df) + len(strat_df)
    random_budget = max(20, target_size - existing_count)
    random_df = extract_random_sample(df, n=random_budget)

    # 4. Combine and Deduplicate
    combined_df = pd.concat([outlier_df, strat_df, random_df], ignore_index=False)
    # Deduplicate by index, keeping outlier/representative tags if duplicate
    combined_df = combined_df[~combined_df.index.duplicated(keep='first')]

    # Trim to target size if slightly exceeded
    if len(combined_df) > target_size + 10:
        combined_df = combined_df.head(target_size)

    # Build Markdown summary representation
    lines = []
    lines.append(f"### 🔬 Multi-Strategy Smart Sample ({len(combined_df)} rows sampled from {total_rows:,} total rows)")
    lines.append(f"- **Random Baseline:** {len(combined_df[combined_df['_sample_origin'] == 'Random Baseline'])} rows (Uniform Distribution)")
    lines.append(f"- **Statistical Outliers:** {len(combined_df[combined_df['_sample_origin'] == 'Statistical Outlier'])} rows (Z-Score & IQR Anomalies)")
    lines.append(f"- **Category Representatives:** {len(combined_df[combined_df['_sample_origin'] == 'Category Representative'])} rows (Stratified Coverage)\n")

    if outlier_notes:
        lines.append("#### ⚠️ Highlighted Statistical Outliers Detected:")
        for note in outlier_notes[:6]:
            lines.append(f"- {note}")
        lines.append("")

    lines.append("#### Data Sample Grid (with Origin Tags):")
    # Display preview table (drop internal note col for clean markdown table if present)
    display_cols = [c for c in combined_df.columns if c != "_outlier_note"]
    lines.append(combined_df[display_cols].head(25).to_markdown(index=False))

    return combined_df, "\n".join(lines)
