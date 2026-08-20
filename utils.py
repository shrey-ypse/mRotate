import os
import re
import time
import sys
import traceback
from io import StringIO
import pandas as pd
from openai import OpenAI
import streamlit as st
import requests

def get_api_key():
    """Retrieves the OpenRouter API Key from .env or environment variable."""
    # Attempt to load from environment (set by dotenv)
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        # Streamlit secrets fallback
        try:
            api_key = st.secrets["OPENROUTER_API_KEY"]
        except Exception:
            pass
    return api_key

def get_gemini_api_key():
    """Retrieves the Google Gemini API Key from .env or environment variable."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        try:
            api_key = st.secrets["GEMINI_API_KEY"]
        except Exception:
            pass
    return api_key

def parse_gemini_retry_delay(response_text):
    """
    Parses Google's JSON error response to extract the requested retry delay.
    Example payload contains a 'retryDelay' string like '46.348647481s'.
    """
    import json
    try:
        data = json.loads(response_text)
        details = data.get("error", {}).get("details", [])
        for detail in details:
            if detail.get("@type") == "type.googleapis.com/google.rpc.RetryInfo":
                delay_str = detail.get("retryDelay", "")
                # Extract numeric value from string (e.g., "46.348647481s" -> 46.348...)
                match = re.search(r"([\d\.]+)", delay_str)
                if match:
                    return float(match.group(1)) + 1.5  # Add a 1.5s safety buffer
    except Exception:
        pass
    return None

def call_gemini_api(system_prompt, user_prompt, api_key, model_name="gemini-2.5-flash", max_retries=3):
    """
    Calls the Google Gemini API directly using the REST endpoints.
    Allows bypassing OpenRouter entirely for Gemini calls.
    Includes retry logic and auto-sleep for rate limits (429) and transient errors (503, 500).
    """
    if not api_key:
        return {
            "success": False,
            "error": "Gemini API key is missing. Please set it in the .env file or UI sidebar."
        }

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
    headers = {"Content-Type": "application/json"}
    
    # Construct request payload
    data = {
        "contents": [
            {
                "parts": [{"text": user_prompt}]
            }
        ],
        "systemInstruction": {
            "parts": [{"text": system_prompt}]
        }
    }
    
    last_error = ""
    for attempt in range(max_retries + 1):
        try:
            response = requests.post(url, headers=headers, json=data, timeout=45)
            if response.status_code == 200:
                res_json = response.json()
                try:
                    content = res_json['candidates'][0]['content']['parts'][0]['text']
                    return {
                        "success": True,
                        "model_used": model_name,
                        "content": content
                    }
                except (KeyError, IndexError) as parse_err:
                    return {
                        "success": False,
                        "error": f"Failed to parse Gemini API response structure: {parse_err}. Response JSON: {res_json}"
                    }
            elif response.status_code == 429:
                last_error = f"API returned status 429: {response.text}"
                
                # Check error response for recommended retry delay
                delay = parse_gemini_retry_delay(response.text)
                if not delay:
                    # Fall back to checking headers
                    retry_after = response.headers.get("Retry-After")
                    if retry_after:
                        try:
                            delay = float(retry_after) + 1.5
                        except ValueError:
                            delay = 20.0
                    else:
                        delay = 15.0 * (attempt + 1) # Exponential default delay
                
                st.sidebar.warning(f"Gemini API rate limit hit. Pausing for {delay:.1f}s before retry ({attempt + 1}/{max_retries + 1})...")
                time.sleep(delay)
            elif response.status_code in [503, 500]:
                last_error = f"API returned status {response.status_code}: {response.text}"
                delay = 10.0 * (attempt + 1)
                st.sidebar.warning(f"Gemini API unavailable ({response.status_code}). Pausing for {delay:.1f}s before retry ({attempt + 1}/{max_retries + 1})...")
                time.sleep(delay)
            else:
                # Other status codes (like 400 Bad Request, 401 Unauthorized) shouldn't be retried
                return {
                    "success": False,
                    "error": f"Gemini API returned status {response.status_code}: {response.text}"
                }
        except Exception as e:
            last_error = str(e)
            delay = 10.0 * (attempt + 1)
            st.sidebar.warning(f"Connection to Gemini API failed: {last_error[:100]}... Pausing for {delay:.1f}s before retry...")
            time.sleep(delay)

    return {
        "success": False,
        "error": f"Gemini API failed after {max_retries} attempts. Last error: {last_error}"
    }

def call_openrouter_api(model_name, messages, api_key, max_retries=2, fallback_models=None):
    """
    Calls the OpenRouter API using the openai Python library.
    Implements retry logic and fallbacks if the primary model fails.
    """
    if not api_key:
        return {
            "success": False,
            "error": "OpenRouter API key is missing. Please set it in the .env file or UI sidebar."
        }

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    models_to_try = [model_name]
    if fallback_models:
        for fb in fallback_models:
            if fb not in models_to_try:
                models_to_try.append(fb)

    last_error = ""
    for model in models_to_try:
        for attempt in range(max_retries + 1):
            try:
                # Call OpenRouter API
                response = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    extra_headers={
                        "HTTP-Referer": "http://localhost:8501",
                        "X-Title": "Hybrid AI Data Insight System",
                    }
                )
                content = response.choices[0].message.content
                return {
                    "success": True,
                    "model_used": model,
                    "content": content
                }
            except Exception as e:
                last_error = str(e)
                # Wait before retrying (exponential backoff)
                time.sleep(1.5 ** attempt)
        
        # If the primary model failed all attempts, show warning and proceed to next fallback
        st.sidebar.warning(f"Model '{model}' failed: {last_error[:100]}... Trying fallback.")

    return {
        "success": False,
        "error": f"All models failed. Last error: {last_error}"
    }

def get_df_summary(df: pd.DataFrame) -> str:
    """
    Generates a detailed text summary of a DataFrame's metadata, 
    including column data types, missing values, descriptive statistics, 
    and a sample of the first 10 rows. This summary is small enough to 
    fit within LLM context windows while preserving dataset characteristics.
    """
    num_rows, num_cols = df.shape
    
    # Column details
    col_info = []
    for col in df.columns:
        dtype = str(df[col].dtype)
        null_count = df[col].isnull().sum()
        null_pct = (null_count / num_rows) * 100
        nunique = df[col].nunique()
        
        # Get a few sample values (convert to string, drop nulls)
        samples = df[col].dropna().head(3).tolist()
        samples_str = ", ".join([str(s)[:30] for s in samples])
        
        col_info.append(
            f"- **{col}**: type={dtype} | nulls={null_count} ({null_pct:.1f}%) | uniques={nunique} | samples=[{samples_str}]"
        )
    
    # Statistical summary
    try:
        desc = df.describe(include='all').to_string()
    except Exception:
        try:
            desc = df.describe().to_string()
        except Exception:
            desc = "Unable to compute descriptive statistics."

    # Multi-Strategy Smart Sample (Random + Outliers + Stratified Representatives)
    import sampler
    _, smart_sample_markdown = sampler.build_smart_sample(df, target_size=50)

    summary_template = f"""### Dataset Overview
- Number of Rows: {num_rows:,}
- Number of Columns: {num_cols}

### Column Metadata
{chr(10).join(col_info)}

### Summary Statistics
```
{desc}
```

### Multi-Strategy Data Slices (Representative & Outliers)
{smart_sample_markdown}
"""
    return summary_template

def extract_python_code(text: str) -> str:
    """Extracts Python code from Markdown code blocks."""
    # Look for ```python ... ```
    pattern = r"```(?:python)?\s*(.*?)\s*```"
    match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return text.strip()

def run_cleaning_code(code_str: str, df: pd.DataFrame):
    """
    Runs Python cleaning code inside a local context.
    Takes code text, extracts python code blocks, and runs it with df.
    """
    clean_code = extract_python_code(code_str)
    
    # Prepare namespace with pandas and numpy pre-loaded
    import numpy as np
    local_vars = {
        'df': df.copy(),
        'pd': pd,
        'np': np
    }
    
    # Capture standard output and errors
    old_stdout = sys.stdout
    redirected_output = sys.stdout = StringIO()
    
    success = True
    error_msg = ""
    
    try:
        # Run code locally (passing local_vars as both globals and locals prevents lambda scope NameErrors)
        exec(clean_code, local_vars, local_vars)
    except Exception as e:
        success = False
        error_msg = f"Runtime Error: {str(e)}\n\nTraceback:\n{traceback.format_exc()}"
    finally:
        # Restore stdout
        sys.stdout = old_stdout
        captured_stdout = redirected_output.getvalue()

    if success:
        df_new = local_vars.get('df')
        if not isinstance(df_new, pd.DataFrame):
            success = False
            error_msg = "The script executed but failed to return 'df' as a pandas DataFrame."
            return success, df, error_msg, clean_code, captured_stdout
        return success, df_new, "", clean_code, captured_stdout
    else:
        return success, df, error_msg, clean_code, captured_stdout

def compute_dataset_diff_audit(raw_df: pd.DataFrame, cleaned_df: pd.DataFrame) -> dict:
    """
    Computes an audit of differences between raw and cleaned dataframes.
    Identifies rows removed, columns removed/added, datatype transformations,
    and missing value reductions.
    """
    raw_rows, raw_cols = raw_df.shape
    clean_rows, clean_cols = cleaned_df.shape
    
    rows_dropped = raw_rows - clean_rows
    rows_dropped_pct = round((rows_dropped / raw_rows * 100), 2) if raw_rows > 0 else 0
    
    raw_col_set = set(raw_df.columns)
    clean_col_set = set(cleaned_df.columns)
    
    cols_removed = list(raw_col_set - clean_col_set)
    cols_added = list(clean_col_set - raw_col_set)
    
    # Common columns dtype transitions
    common_cols = list(raw_col_set.intersection(clean_col_set))
    dtype_changes = []
    for col in common_cols:
        raw_t = str(raw_df[col].dtype)
        clean_t = str(cleaned_df[col].dtype)
        if raw_t != clean_t:
            dtype_changes.append({
                "column": col,
                "before": raw_t,
                "after": clean_t
            })
            
    raw_nulls = int(raw_df.isnull().sum().sum())
    clean_nulls = int(cleaned_df.isnull().sum().sum())
    nulls_resolved = raw_nulls - clean_nulls
    
    raw_dupes = int(raw_df.duplicated().sum())
    clean_dupes = int(cleaned_df.duplicated().sum())
    dupes_removed = raw_dupes - clean_dupes
    
    # Build markdown comparison table
    audit_table_md = f"""| Metric | Pre-Cleaning (Raw) | Post-Cleaning (Cleaned) | Net Impact |
| :--- | :--- | :--- | :--- |
| **Total Rows** | {raw_rows:,} | {clean_rows:,} | {rows_dropped:+,} ({rows_dropped_pct}%) |
| **Total Columns** | {raw_cols} | {clean_cols} | {clean_cols - raw_cols:+} |
| **Missing Values (Cells)** | {raw_nulls:,} | {clean_nulls:,} | {-nulls_resolved:+,} |
| **Duplicate Rows** | {raw_dupes:,} | {clean_dupes:,} | {-dupes_removed:+,} |
"""
    
    return {
        "raw_shape": (raw_rows, raw_cols),
        "clean_shape": (clean_rows, clean_cols),
        "rows_dropped": rows_dropped,
        "rows_dropped_pct": rows_dropped_pct,
        "cols_removed": cols_removed,
        "cols_added": cols_added,
        "dtype_changes": dtype_changes,
        "raw_nulls": raw_nulls,
        "clean_nulls": clean_nulls,
        "nulls_resolved": nulls_resolved,
        "raw_dupes": raw_dupes,
        "clean_dupes": clean_dupes,
        "dupes_removed": dupes_removed,
        "audit_table_md": audit_table_md
    }

