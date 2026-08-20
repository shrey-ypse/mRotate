import streamlit as st
import pandas as pd
import os
import re
import json
from dotenv import load_dotenv

# Load local environment variables (.env)
load_dotenv(override=True)

import utils
import agents
import evidence_engine
import guardrails
import sampler
from chat_agent import DataChatAgent

# Set Streamlit Page Configuration
st.set_page_config(
    page_title="MRotate AI — Neuro-Symbolic Multi-Agent Data Intelligence",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom High-End Styling & Design Tokens
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    .hero-container {
        padding: 2.2rem 2.2rem 1.8rem 2.2rem;
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.7) 0%, rgba(15, 23, 42, 0.85) 100%);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 18px;
        box-shadow: 0 12px 40px rgba(0, 0, 0, 0.35);
        backdrop-filter: blur(12px);
        margin-bottom: 2rem;
        position: relative;
        overflow: hidden;
    }

    .hero-container::before {
        content: '';
        position: absolute;
        top: -50%;
        right: -20%;
        width: 300px;
        height: 300px;
        background: radial-gradient(circle, rgba(75, 142, 255, 0.15) 0%, transparent 70%);
        border-radius: 50%;
        pointer-events: none;
    }

    .main-title {
        font-size: 2.8rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        background: linear-gradient(135deg, #FFFFFF 30%, #94A3B8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.4rem;
    }

    .subtitle {
        font-size: 1.1rem;
        color: #94A3B8;
        font-weight: 400;
        margin-bottom: 1.2rem;
        line-height: 1.5;
    }

    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.35rem 0.85rem;
        background: rgba(59, 130, 246, 0.15);
        border: 1px solid rgba(59, 130, 246, 0.35);
        border-radius: 30px;
        font-size: 0.82rem;
        font-weight: 600;
        color: #60A5FA;
    }

    .status-dot {
        width: 8px;
        height: 8px;
        background-color: #3B82F6;
        border-radius: 50%;
        box-shadow: 0 0 8px #3B82F6;
    }

    .badge {
        padding: 0.3rem 0.75rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
    }

    .badge-success {
        background-color: rgba(34, 197, 94, 0.15);
        color: #4ADE80;
        border: 1px solid rgba(34, 197, 94, 0.35);
    }

    .badge-warning {
        background-color: rgba(234, 179, 8, 0.15);
        color: #FACC15;
        border: 1px solid rgba(234, 179, 8, 0.35);
    }

    .badge-danger {
        background-color: rgba(239, 68, 68, 0.15);
        color: #F87171;
        border: 1px solid rgba(239, 68, 68, 0.35);
    }

    .badge-info {
        background-color: rgba(59, 130, 246, 0.15);
        color: #60A5FA;
        border: 1px solid rgba(59, 130, 246, 0.35);
    }

    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(30, 41, 59, 0.6) 0%, rgba(15, 23, 42, 0.7) 100%);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 1.2rem 1.4rem;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.15);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }

    div[data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        border-color: rgba(99, 102, 241, 0.4);
    }

    div[data-testid="stContainer"] {
        border-radius: 14px;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: rgba(15, 23, 42, 0.5);
        padding: 6px;
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.06);
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 18px;
        font-weight: 600;
        font-size: 0.9rem;
        color: #94A3B8;
        border: none;
        transition: all 0.2s ease;
    }

    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, rgba(59, 130, 246, 0.2) 0%, rgba(99, 102, 241, 0.25) 100%) !important;
        color: #FFFFFF !important;
        border: 1px solid rgba(99, 102, 241, 0.4) !important;
    }
</style>
""", unsafe_allow_html=True)

# Initialize Session State
if "raw_df" not in st.session_state:
    st.session_state.raw_df = None
if "cleaned_df" not in st.session_state:
    st.session_state.cleaned_df = None
if "cleaning_code" not in st.session_state:
    st.session_state.cleaning_code = None
if "cleaning_stdout" not in st.session_state:
    st.session_state.cleaning_stdout = None
if "cleaning_error" not in st.session_state:
    st.session_state.cleaning_error = None
if "agent_outputs" not in st.session_state:
    st.session_state.agent_outputs = {}
if "pipeline_run" not in st.session_state:
    st.session_state.pipeline_run = False
if "evidence_package_text" not in st.session_state:
    st.session_state.evidence_package_text = None
if "evidence_package_raw" not in st.session_state:
    st.session_state.evidence_package_raw = None
if "claim_evaluations" not in st.session_state:
    st.session_state.claim_evaluations = []
if "cleaning_audit" not in st.session_state:
    st.session_state.cleaning_audit = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "chat_agent" not in st.session_state:
    st.session_state.chat_agent = DataChatAgent()
if "pending_chat_prompt" not in st.session_state:
    st.session_state.pending_chat_prompt = None

# Sidebar Layout
st.sidebar.image("https://img.icons8.com/nolan/96/combo-chart.png", width=64)
st.sidebar.markdown("### MRotate AI")
st.sidebar.caption("Multi-Agent Reasoning, Observational Testing & Analytical Traceability")
st.sidebar.markdown("---")

# 1. API Key Configuration
api_key_from_env = utils.get_api_key()
if api_key_from_env:
    st.sidebar.markdown(
        '<div class="badge badge-success">🔑 OpenRouter Key loaded</div>',
        unsafe_allow_html=True
    )
    api_key = api_key_from_env
else:
    st.sidebar.markdown(
        '<div class="badge badge-warning">⚠️ OpenRouter Key missing</div>',
        unsafe_allow_html=True
    )
    api_key = st.sidebar.text_input(
        "Enter OpenRouter API Key:",
        type="password",
        help="Paste your 'sk-or-...' key from OpenRouter."
    )

# Gemini API Key Configuration
gemini_key_from_env = utils.get_gemini_api_key()
if gemini_key_from_env:
    st.sidebar.markdown(
        '<div class="badge badge-success">🔑 Gemini Key loaded</div>',
        unsafe_allow_html=True
    )
    gemini_key = gemini_key_from_env
else:
    gemini_key = st.sidebar.text_input(
        "Enter Gemini API Key (Direct):",
        type="password",
        help="Paste your Google AI Studio API key here to run Gemini models directly and bypass OpenRouter."
    )

# 2. Pipeline Controls
with st.sidebar.expander("⚙️ Rate-Limit & API Routing Settings", expanded=True):
    cooldown_seconds = st.slider(
        "Cooldown delay (seconds) between steps",
        min_value=0,
        max_value=30,
        value=3,
        help="Delays consecutive API calls to avoid triggering 429 rate limit exceeded errors."
    )
    
    st.markdown("**Bypass OpenRouter (Direct Gemini API):**")
    use_gemini_detector = st.checkbox("Agent 1: Domain Detector", value=True)
    use_gemini_cleaner = st.checkbox("Agent 2: Cleaner", value=True)
    use_gemini_insights = st.checkbox("Agent 3: Insight Generator", value=True)
    use_gemini_validator = st.checkbox("Agent 4: Validator", value=True)
    use_gemini_verifier = st.checkbox("Agent 5: Verifier", value=True)
    use_gemini_chairman = st.checkbox("Agent 6: Chairman", value=True)

# 3. Model Settings & Override Sidebar Section
with st.sidebar.expander("🛠️ Advanced Agent Models Setup"):
    st.markdown("Customize which models run each step.")
    model_detector = st.text_input("Agent 1: Domain Detector Model", value=agents.USER_MODELS["domain_detector"])
    model_cleaner = st.text_input("Agent 2: Cleaner Model", value=agents.USER_MODELS["cleaner"])
    model_insights = st.text_input("Agent 3: Insight Generator Model", value=agents.USER_MODELS["insight_generator"])
    model_validator = st.text_input("Agent 4: Validator Model", value=agents.USER_MODELS["validator"])
    model_verifier = st.text_input("Agent 5: Verifier Model", value=agents.USER_MODELS["verifier"])
    model_chairman = st.text_input("Agent 6: Chairman Model", value=agents.USER_MODELS["chairman"])

st.sidebar.markdown("---")
if st.sidebar.button("🗑️ Clear Session State"):
    st.session_state.raw_df = None
    st.session_state.cleaned_df = None
    st.session_state.cleaning_code = None
    st.session_state.cleaning_stdout = None
    st.session_state.cleaning_error = None
    st.session_state.agent_outputs = {}
    st.session_state.pipeline_run = False
    st.session_state.evidence_package_text = None
    st.session_state.evidence_package_raw = None
    st.session_state.claim_evaluations = []
    st.session_state.cleaning_audit = None
    st.session_state.chat_history = []
    st.session_state.pending_chat_prompt = None
    st.rerun()

# Main Area Layout
st.markdown("""
<div class="hero-container">
    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
        <div class="status-pill">
            <span class="status-dot"></span> MRotate Engine Active
        </div>
        <div class="badge badge-info">
            Neuro-Symbolic Architecture • V2.0
        </div>
    </div>
    <div class="main-title">MRotate AI</div>
    <div class="subtitle"><strong>M.R.O.T.A.T.E.</strong> — <strong>M</strong>ulti-agent <strong>R</strong>easoning, <strong>O</strong>bservational <strong>T</strong>esting, and <strong>A</strong>nalytical <strong>T</strong>raceability <strong>E</strong>ngine. An enterprise-grade neuro-symbolic platform pairing specialized LLMs with deterministic mathematical proofs.</div>
</div>
""", unsafe_allow_html=True)

# Main Explanation if no file loaded
if st.session_state.raw_df is None:
    col1, col2, col3 = st.columns(3)
    with col1:
        with st.container(border=True):
            st.markdown("#### 🕵️ Ingestion & Cleaning")
            st.markdown('<div class="badge badge-info">Agent 1 & 2</div>', unsafe_allow_html=True)
            st.caption("Identifies business domain, isolates data defects, and writes localized Python cleaning scripts with full changelog auditing.")
            
    with col2:
        with st.container(border=True):
            st.markdown("#### 📊 Deterministic Math")
            st.markdown('<div class="badge badge-success">Deterministic Engine</div>', unsafe_allow_html=True)
            st.caption(r"Computes population-wide $\chi^2$ independence tests, group difference tests, Z-score outliers, and stratified cross-tabs.")
            
    with col3:
        with st.container(border=True):
            st.markdown("#### 🛡️ Guardrails & Synthesis")
            st.markdown('<div class="badge badge-warning">Agents 3–6 + Chat</div>', unsafe_allow_html=True)
            st.caption("Audits numbers against ground truth, enforces observational language guardrails, synthesizes reports, and powers interactive Q&A.")

# File Uploader
uploaded_file = st.file_uploader("Upload Dataset (CSV)", type=["csv"], help="Upload any structured dataset to begin.")

if uploaded_file is not None:
    if st.session_state.raw_df is None:
        try:
            st.session_state.raw_df = pd.read_csv(uploaded_file)
            st.session_state.cleaned_df = None
            st.session_state.agent_outputs = {}
            st.session_state.pipeline_run = False
        except Exception as e:
            st.error(f"Error loading CSV file: {e}")

    if st.session_state.raw_df is not None:
        df = st.session_state.raw_df
        rows, cols = df.shape

        # Compute Telemetry Metrics
        null_total = int(df.isnull().sum().sum())
        total_cells = df.shape[0] * df.shape[1]
        cleanliness_pct = round(100.0 - (null_total / max(1, total_cells) * 100.0), 2)
        outlier_rows, outlier_notes = sampler.extract_statistical_outliers(df, max_outliers=15)
        outlier_count = len(outlier_rows)
        memory_mb = round(df.memory_usage(deep=True).sum() / (1024 * 1024), 2)

        # Enterprise Telemetry Strip
        st.markdown(f"""
        <div style="display: flex; gap: 0.8rem; margin-top: 0.5rem; margin-bottom: 1.2rem; flex-wrap: wrap;">
            <div class="badge badge-info" style="font-size: 0.85rem; padding: 0.45rem 0.95rem;">
                📦 <strong>Records:</strong> &nbsp;{rows:,} Rows
            </div>
            <div class="badge badge-info" style="font-size: 0.85rem; padding: 0.45rem 0.95rem;">
                📐 <strong>Dimensions:</strong> &nbsp;{cols} Columns
            </div>
            <div class="badge badge-warning" style="font-size: 0.85rem; padding: 0.45rem 0.95rem;">
                ⚠️ <strong>Anomalies:</strong> &nbsp;{outlier_count} Outliers Isolated
            </div>
            <div class="badge badge-success" style="font-size: 0.85rem; padding: 0.45rem 0.95rem;">
                🛡️ <strong>Cleanliness:</strong> &nbsp;{cleanliness_pct}%
            </div>
            <div class="badge badge-success" style="font-size: 0.85rem; padding: 0.45rem 0.95rem;">
                🔒 <strong>Sandbox:</strong> &nbsp;Local Isolated Env
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        with st.expander("📊 Interactive Enterprise Dataset Explorer & Slices", expanded=True):
            tab_smart_sample, tab_preview, tab_schema = st.tabs([
                "🔬 Smarter Slices (Outliers & Class Reps)", 
                "📋 Dynamic Dataset Explorer", 
                "📊 Schema & Missing Value Matrix"
            ])

            # Tab 1: Smarter Slices (Default)
            with tab_smart_sample:
                smart_df, smart_desc = sampler.build_smart_sample(df, target_size=50)
                st.markdown(
                    '<div class="badge badge-info" style="margin-bottom: 0.8rem;">Multi-Strategy Active: Uniform Baseline N=50 + Statistical Outliers (|Z|>2.5) + Stratified Category Reps</div>', 
                    unsafe_allow_html=True
                )
                if outlier_notes:
                    with st.expander(f"⚠️ Inspect {len(outlier_notes)} Flagged Anomaly Annotations", expanded=False):
                        for note in outlier_notes:
                            st.markdown(f"- {note}")
                st.dataframe(smart_df, use_container_width=True)

            # Tab 2: Dynamic Dataset Explorer
            with tab_preview:
                row_col, col_filter_col = st.columns([1, 2])
                with row_col:
                    row_choice = st.radio(
                        "Display Rows Limit:",
                        options=[25, 50, 100, 200, "All"],
                        index=1,
                        horizontal=True,
                        help="Select how many records to render in the scrollable view."
                    )
                with col_filter_col:
                    selected_cols = st.multiselect(
                        "Filter Columns (leave empty for all):",
                        options=list(df.columns),
                        default=[],
                        help="Select specific columns to inspect."
                    )
                
                view_df = df[selected_cols] if selected_cols else df
                if row_choice == "All":
                    st.dataframe(view_df, use_container_width=True)
                else:
                    st.dataframe(view_df.head(int(row_choice)), use_container_width=True)

            # Tab 3: Schema Matrix
            with tab_schema:
                null_counts = df.isnull().sum()
                dtypes = df.dtypes
                unique_counts = df.nunique()
                schema_df = pd.DataFrame({
                    "Feature": df.columns,
                    "Data Type": dtypes.astype(str).values,
                    "Missing Values": null_counts.values,
                    "Missing %": (null_counts.values / len(df) * 100).round(2),
                    "Unique Cardinality": unique_counts.values
                }).reset_index(drop=True)
                st.dataframe(schema_df, use_container_width=True)

        if not st.session_state.pipeline_run:
            if st.button("🚀 Run Multi-Agent Analysis Pipeline", type="primary", use_container_width=True):
                needs_openrouter = not (use_gemini_detector and use_gemini_cleaner and use_gemini_insights and use_gemini_validator and use_gemini_verifier and use_gemini_chairman)
                needs_gemini = use_gemini_detector or use_gemini_cleaner or use_gemini_insights or use_gemini_validator or use_gemini_verifier or use_gemini_chairman
                
                if needs_openrouter and not api_key:
                    st.error("Missing OpenRouter API Key. Please provide it in the sidebar.")
                elif needs_gemini and not gemini_key:
                    st.error("Missing Gemini API Key. Please provide it in the sidebar.")
                else:
                    st.session_state.pipeline_run = True
                    st.rerun()

# Run Pipeline Execution Logic
if st.session_state.pipeline_run and st.session_state.raw_df is not None:
    if "Chairman" not in st.session_state.agent_outputs:
        st.markdown("### ⚙️ Executing Agent Analysis Pipeline (V1.1 Hardened)")
        progress_bar = st.progress(0.0)
        status_text = st.empty()
        import time

        with st.spinner("Computing initial dataset metadata summary..."):
            raw_summary = utils.get_df_summary(st.session_state.raw_df)
            
        # STEP 1: Domain Detector
        if "Domain Detector" not in st.session_state.agent_outputs:
            status_text.markdown(f"🕵️ **Step 1/6: Running Domain Detector...** *(Model: {model_detector})*")
            progress_bar.progress(0.15)
            
            agent = agents.DomainDetectorAgent(model=model_detector)
            res = agent.run(
                user_prompt=raw_summary,
                openrouter_key=api_key,
                gemini_key=gemini_key,
                use_gemini_direct=use_gemini_detector
            )
            
            if res["success"]:
                st.session_state.agent_outputs["Domain Detector"] = res["content"]
                st.toast("Domain Detector completed successfully!", icon="🕵️")
                if cooldown_seconds > 0:
                    time.sleep(cooldown_seconds)
            else:
                st.error(f"Domain Detector Failed: {res['error']}")
                st.session_state.pipeline_run = False
                st.stop()
                
        # STEP 2: Cleaner
        if "Cleaner" not in st.session_state.agent_outputs:
            status_text.markdown(f"🧹 **Step 2/6: Running Data Cleaner...** *(Model: {model_cleaner})*")
            progress_bar.progress(0.30)
            
            agent = agents.CleanerAgent(model=model_cleaner)
            detector_report = st.session_state.agent_outputs["Domain Detector"]
            prompt = f"Dataset metadata:\n{raw_summary}\n\nDomain and quality assessment:\n{detector_report}\n\nPlease clean the dataframe 'df' locally and explain your decisions."
            
            res = agent.run(
                user_prompt=prompt,
                openrouter_key=api_key,
                gemini_key=gemini_key,
                use_gemini_direct=use_gemini_cleaner
            )
            
            if res["success"]:
                cleaner_resp = res["content"]
                st.session_state.agent_outputs["Cleaner_raw"] = cleaner_resp
                
                with st.spinner("Executing cleaning script locally..."):
                    success, df_new, err_msg, clean_code, stdout_capture = utils.run_cleaning_code(
                        cleaner_resp, st.session_state.raw_df
                    )
                    st.session_state.cleaning_code = clean_code
                    st.session_state.cleaning_stdout = stdout_capture
                    
                    if success:
                        st.session_state.cleaned_df = df_new
                        st.session_state.agent_outputs["Cleaner"] = cleaner_resp
                        st.toast("Cleaning script executed successfully!", icon="🧹")
                    else:
                        st.session_state.cleaning_error = err_msg
                        st.session_state.agent_outputs["Cleaner"] = f"{cleaner_resp}\n\n### Execution Failure\n{err_msg}"
                        st.error("Cleaning execution failed. Falling back to original data.")
                        st.session_state.cleaned_df = st.session_state.raw_df.copy()
                        
                # Compute cleaning audit and deterministic evidence package
                st.session_state.cleaning_audit = utils.compute_dataset_diff_audit(
                    st.session_state.raw_df, st.session_state.cleaned_df
                )
                raw_ev, text_ev = evidence_engine.build_evidence_package(st.session_state.cleaned_df)
                st.session_state.evidence_package_raw = raw_ev
                st.session_state.evidence_package_text = text_ev

                if cooldown_seconds > 0:
                    time.sleep(cooldown_seconds)
            else:
                st.error(f"Cleaner Agent Failed: {res['error']}")
                st.session_state.pipeline_run = False
                st.stop()
                
        # STEP 3: Insight Generator (Uses Deterministic Evidence Package)
        if "Insight Generator" not in st.session_state.agent_outputs:
            status_text.markdown(f"💡 **Step 3/6: Proposing Business Insights grounded in Evidence...** *(Model: {model_insights})*")
            progress_bar.progress(0.48)
            
            agent = agents.InsightGeneratorAgent(model=model_insights)
            evidence_text = st.session_state.evidence_package_text
            detector_report = st.session_state.agent_outputs["Domain Detector"]
            
            prompt = f"""Domain Context:
{detector_report}

Here is the DETERMINISTIC STATISTICAL EVIDENCE PACKAGE computed from the full cleaned population dataset:
{evidence_text}

Please propose the top 5 high-impact candidate business insights grounded strictly in these statistics."""
            
            res = agent.run(
                user_prompt=prompt,
                openrouter_key=api_key,
                gemini_key=gemini_key,
                use_gemini_direct=use_gemini_insights
            )
            
            if res["success"]:
                st.session_state.agent_outputs["Insight Generator"] = res["content"]
                st.toast("Insight Generator completed successfully!", icon="💡")
                if cooldown_seconds > 0:
                    time.sleep(cooldown_seconds)
            else:
                st.error(f"Insight Generator Failed: {res['error']}")
                st.session_state.pipeline_run = False
                st.stop()
                
        # STEP 4: Validator (Validates against deterministic numbers)
        if "Validator" not in st.session_state.agent_outputs:
            status_text.markdown(f"📐 **Step 4/6: Validating Numerical Calculations...** *(Model: {model_validator})*")
            progress_bar.progress(0.65)
            
            agent = agents.ValidatorAgent(model=model_validator)
            evidence_text = st.session_state.evidence_package_text
            insights = st.session_state.agent_outputs["Insight Generator"]
            
            prompt = f"""Here is the deterministic evidence package:
{evidence_text}

Here are the candidate insights:
{insights}

Please validate each numerical claim, cited rate, and statistical test against the evidence package."""
            
            res = agent.run(
                user_prompt=prompt,
                openrouter_key=api_key,
                gemini_key=gemini_key,
                use_gemini_direct=use_gemini_validator
            )
            
            if res["success"]:
                st.session_state.agent_outputs["Validator"] = res["content"]
                st.toast("Validator completed successfully!", icon="📐")
                if cooldown_seconds > 0:
                    time.sleep(cooldown_seconds)
            else:
                st.error(f"Validator Agent Failed: {res['error']}")
                st.session_state.pipeline_run = False
                st.stop()
                
        # STEP 5: Verifier (Fact-checking and Causal Language Guard)
        if "Verifier" not in st.session_state.agent_outputs:
            status_text.markdown(f"🛡️ **Step 5/6: Screening for Causal Fallacies & Hallucinations...** *(Model: {model_verifier})*")
            progress_bar.progress(0.82)
            
            agent = agents.VerifierAgent(model=model_verifier)
            evidence_text = st.session_state.evidence_package_text
            insights = st.session_state.agent_outputs["Insight Generator"]
            val_rep = st.session_state.agent_outputs["Validator"]
            
            prompt = f"""Deterministic Evidence Package:
{evidence_text}

Candidate Insights:
{insights}

Validator Audit:
{val_rep}

Please audit for causal overreach, ungrounded conclusions, and logical leaps."""
            
            res = agent.run(
                user_prompt=prompt,
                openrouter_key=api_key,
                gemini_key=gemini_key,
                use_gemini_direct=use_gemini_verifier
            )
            
            if res["success"]:
                st.session_state.agent_outputs["Verifier"] = res["content"]
                st.toast("Verifier completed successfully!", icon="🛡️")
                
                # Run deterministic claim evaluation & failure logging
                raw_claims = guardrails.ClaimEvaluator.extract_structured_claims(insights)
                claim_evals = []
                for rc in raw_claims:
                    ev = guardrails.ClaimEvaluator.evaluate_claim_evidence(rc, st.session_state.evidence_package_raw)
                    claim_evals.append(ev)
                st.session_state.claim_evaluations = claim_evals
                guardrails.FailureLogger.log_evaluations(claim_evals)

                if cooldown_seconds > 0:
                    time.sleep(cooldown_seconds)
            else:
                st.error(f"Verifier Agent Failed: {res['error']}")
                st.session_state.pipeline_run = False
                st.stop()
                
        # STEP 6: Chairman (Final Executive Synthesis)
        if "Chairman" not in st.session_state.agent_outputs:
            status_text.markdown(f"👑 **Step 6/6: Synthesizing Final Executive Report...** *(Model: {model_chairman})*")
            progress_bar.progress(1.0)
            
            agent = agents.ChairmanAgent(model=model_chairman)
            domain_rep = st.session_state.agent_outputs["Domain Detector"]
            clean_rep = st.session_state.agent_outputs["Cleaner"]
            insights_rep = st.session_state.agent_outputs["Insight Generator"]
            val_rep = st.session_state.agent_outputs["Validator"]
            ver_rep = st.session_state.agent_outputs["Verifier"]
            
            # Formulate claim evaluation summary for Chairman
            eval_summary = []
            for ev in st.session_state.claim_evaluations:
                eval_summary.append(f"- Insight: '{ev['title']}' | Status: {ev['status']} | Strength: {ev['strength']} | Audit: {ev['evaluation_reason']}")
            eval_summary_text = "\n".join(eval_summary)

            prompt = f"""You must synthesize a final Executive Insights Report combining all previous agent findings.

1. Domain Detector Findings:
{domain_rep}

2. Cleaning Changelog:
{clean_rep}

3. Business Insights:
{insights_rep}

4. Statistical Validator Report:
{val_rep}

5. Verification and Fact-Check Report:
{ver_rep}

6. Analytical Claim Statuses:
{eval_summary_text}

Integrate all feedback to produce a single, unified, premium executive report in Markdown. Only present SUPPORTED and qualified HYPOTHESIS items."""
            
            res = agent.run(
                user_prompt=prompt,
                openrouter_key=api_key,
                gemini_key=gemini_key,
                use_gemini_direct=use_gemini_chairman
            )
            
            if res["success"]:
                st.session_state.agent_outputs["Chairman"] = res["content"]
                st.toast("Chairman report generated! Pipeline complete.", icon="🎉")
                st.rerun()
            else:
                st.error(f"Chairman Failed: {res['error']}")
                st.session_state.pipeline_run = False
                st.stop()


# Helper function to parse markdown insights into a CSV dataframe
def parse_insights_to_df(insights_text, claim_evaluations=None):
    insights_list = []
    sections = re.split(r'\n(?=###?\s*(?:\d+|Insight|\*\*Insight))', insights_text)
    
    for idx, section in enumerate(sections):
        if not section.strip() or len(section.strip()) < 30:
            continue
        lines = [l.strip() for l in section.split('\n') if l.strip()]
        title = lines[0].strip('#* ')
        clean_title = re.sub(r'^(?:Insight\s*\d+\s*[:\-]?|\d+\s*[\.\-]?)\s*', '', title, flags=re.IGNORECASE).strip()
        
        stats = "N/A"
        recs = "N/A"
        stats_match = re.search(r'(?:Statistical Support|Statistics|Metrics):\s*(.*?)(?=\n|$)', section, re.IGNORECASE)
        recs_match = re.search(r'(?:Recommendation|Action|Actionable Recommendation):\s*(.*?)(?=\n|$)', section, re.IGNORECASE)
        
        if stats_match:
            stats = stats_match.group(1).strip('* ')
        if recs_match:
            recs = recs_match.group(1).strip('* ')
            
        status = "SUPPORTED"
        strength = "STRONG"
        if claim_evaluations and idx < len(claim_evaluations):
            status = claim_evaluations[idx]["status"]
            strength = claim_evaluations[idx]["strength"]
            
        insights_list.append({
            "Insight Title": clean_title,
            "Analytical Status": status,
            "Evidence Strength": strength,
            "Statistical Support": stats,
            "Recommendation": recs
        })
        
    if not insights_list:
        return pd.DataFrame([{"Insight Summary": "Refer to the executive report.", "Status": "N/A"}])
    return pd.DataFrame(insights_list)


# Render Finished Pipeline Outputs
if "Chairman" in st.session_state.agent_outputs:
    st.markdown("## 🎉 Analysis Pipeline Complete!")
    
    # 1. Cleaning Audit Metrics
    st.markdown("### 🔄 Data Cleaning & Audit Summary")
    raw_df = st.session_state.raw_df
    cleaned_df = st.session_state.cleaned_df if st.session_state.cleaned_df is not None else raw_df
    audit = st.session_state.cleaning_audit or utils.compute_dataset_diff_audit(raw_df, cleaned_df)
    
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("Cleaned Rows", f"{audit['clean_shape'][0]:,}", delta=f"{-audit['rows_dropped']:,} rows" if audit['rows_dropped'] != 0 else None)
    with m2:
        st.metric("Cleaned Columns", f"{audit['clean_shape'][1]}", delta=f"{audit['clean_shape'][1] - audit['raw_shape'][1]} cols" if audit['clean_shape'][1] != audit['raw_shape'][1] else None)
    with m3:
        st.metric("Missing Cells", f"{audit['clean_nulls']:,}", delta=f"{-audit['nulls_resolved']:,} cells" if audit['nulls_resolved'] != 0 else None, delta_color="inverse")
    with m4:
        st.metric("Duplicate Rows", f"{audit['clean_dupes']:,}", delta=f"{-audit['dupes_removed']:,} dupes" if audit['dupes_removed'] != 0 else None, delta_color="inverse")
        
    st.markdown("---")
    
    # 2. Main Interface Tabs
    tab_report, tab_chat, tab_evidence, tab_compare, tab_pipeline, tab_download = st.tabs([
        "👑 Executive Report", 
        "💬 Interactive Data Chat",
        "🔍 Evidence Traceability",
        "📊 Dataset Compare & Audit", 
        "⚙️ Stage Logs & Failure Audit", 
        "📥 Download Center"
    ])
    
    # Tab 1: Executive Report
    with tab_report:
        st.markdown(st.session_state.agent_outputs["Chairman"])

    # Tab 2: Interactive Data Chat
    with tab_chat:
        st.markdown("### 💬 Interactive Dataset Q&A Chat")
        st.caption("Ask questions about relationships, distributions, and outliers in this dataset. Answers are grounded in the Deterministic Evidence Package.")
        
        # Suggested prompt chips
        st.markdown("**Suggested Quick Questions:**")
        chip_col1, chip_col2, chip_col3 = st.columns(3)
        with chip_col1:
            if st.button("💡 Significant Associations?", use_container_width=True):
                st.session_state.pending_chat_prompt = "What are the most statistically significant associations and relationships in this dataset?"
        with chip_col2:
            if st.button("⚠️ Top Numerical Outliers?", use_container_width=True):
                st.session_state.pending_chat_prompt = "What are the most extreme statistical outliers and anomalies detected in this dataset?"
        with chip_col3:
            if st.button("📊 Categorical Breakdown?", use_container_width=True):
                st.session_state.pending_chat_prompt = "Summarize the primary categorical rates and group proportions."
                
        # Display chat messages
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                
        # Input handling
        prompt_input = st.chat_input("Ask any question about this dataset...")
        prompt_to_process = prompt_input or st.session_state.get("pending_chat_prompt")
        
        if prompt_to_process:
            st.session_state.pending_chat_prompt = None
            st.session_state.chat_history.append({"role": "user", "content": prompt_to_process})
            with st.chat_message("user"):
                st.markdown(prompt_to_process)
                
            with st.chat_message("assistant"):
                with st.spinner("Querying deterministic evidence package & smart sample slices..."):
                    chat_agent = st.session_state.get("chat_agent") or DataChatAgent()
                    res = chat_agent.answer_question(
                        user_query=prompt_to_process,
                        chat_history=st.session_state.chat_history[:-1],
                        evidence_text=st.session_state.evidence_package_text or "No evidence generated.",
                        df_summary_text=utils.get_df_summary(cleaned_df),
                        openrouter_key=api_key,
                        gemini_key=gemini_key,
                        use_gemini_direct=True
                    )
                    
                    if res.get("success"):
                        answer_text = res["answer"]
                        st.markdown(answer_text)
                        st.session_state.chat_history.append({"role": "assistant", "content": answer_text})
                        if res.get("has_causal_warning"):
                            st.info("ℹ️ Observational Guardrail: Answer adjusted to emphasize statistical correlation over direct causation.")
                    else:
                        err_text = f"❌ Error: {res.get('error')}"
                        st.error(err_text)
                        st.session_state.chat_history.append({"role": "assistant", "content": err_text})
        
    # Tab 2: Evidence Traceability Drawer
    with tab_evidence:
        st.markdown("### 🔍 Analytical Evidence Traceability & Grounding")
        st.info("Every candidate insight is checked against deterministic population statistics and screened for causal overreach.")
        
        if st.session_state.claim_evaluations:
            for i, ev in enumerate(st.session_state.claim_evaluations, 1):
                status_color = "badge-success" if ev["status"] == "SUPPORTED" else ("badge-warning" if ev["status"] == "HYPOTHESIS" else "badge-danger")
                strength_color = "badge-info" if ev["strength"] == "STRONG" else "badge-warning"
                
                with st.container(border=True):
                    st.markdown(f"#### Insight {i}: {ev['title']}")
                    st.markdown(f'<span class="badge {status_color}">{ev["status"]}</span> <span class="badge {strength_color}">Strength: {ev["strength"]}</span>', unsafe_allow_html=True)
                    st.write(f"**Verification Audit:** {ev['evaluation_reason']}")
                    
                    if ev["causal_audit"]["has_causal_overreach"]:
                        st.warning("⚠️ **Causal Overreach Detected:** The original claim used causal assertions ('causes', 'drives', etc.) on observational data. Observational correlation does not establish causation.")
                    
                    with st.expander("🔬 View Exact Deterministic Calculation Data", expanded=False):
                        if "crosstab" in ev["trace_data"]:
                            ct = ev["trace_data"]["crosstab"]
                            st.markdown(f"**Contingency Matrix:** `{ct['var1']}` × `{ct['var2']}`")
                            st.write(f"**Chi-Square (χ²):** `{ct.get('chi2')}` | **p-value:** `{ct.get('p_value'):.4e}` | **Significant (p < 0.05):** `{ct.get('significant_at_05')}`")
                            # Render breakdown table
                            breakdown_rows = []
                            for b in ct["breakdown"]:
                                row_data = {"Group": b["group"], "Total N": b["total_N"]}
                                for cat_k, cat_v in b["categories"].items():
                                    row_data[f"{cat_k} Count"] = cat_v["count"]
                                    row_data[f"{cat_k} Rate %"] = f"{cat_v['rate_pct']}%"
                                breakdown_rows.append(row_data)
                            st.dataframe(pd.DataFrame(breakdown_rows), use_container_width=True)
                        elif "group_comparison" in ev["trace_data"]:
                            gc = ev["trace_data"]["group_comparison"]
                            st.markdown(f"**Group Difference:** `{gc['numeric_var']}` across `{gc['group_var']}`")
                            st.write(f"**Test:** `{gc.get('test_name')}` | **Statistic:** `{gc.get('test_statistic')}` | **p-value:** `{gc.get('p_value'):.4e}`")
                            st.dataframe(pd.DataFrame(gc["group_breakdown"]), use_container_width=True)
                        elif "correlation" in ev["trace_data"]:
                            cr = ev["trace_data"]["correlation"]
                            st.markdown(f"**Correlation:** `{cr['var1']}` vs `{cr['var2']}`")
                            st.write(f"**Pearson r:** `{cr['pearson_r']}` | **p-value:** `{cr.get('p_value')}` | **Sample N:** `{cr['N']}`")
                        else:
                            st.write("Claim is derived from univariate distribution or general domain schema features.")
        else:
            st.write("No structured claim evaluations available.")
            
    # Tab 3: Compare & Audit
    with tab_compare:
        st.markdown("### 📊 Dataset Transformation & Cleaning Audit")
        st.markdown(audit["audit_table_md"])
        
        if audit["cols_removed"]:
            st.info(f"🗑️ **Columns Removed ({len(audit['cols_removed'])}):** `{', '.join(audit['cols_removed'])}`")
        if audit["dtype_changes"]:
            st.info(f"🔄 **Data Type Conversions ({len(audit['dtype_changes'])}):** " + ", ".join([f"`{d['column']}` ({d['before']} → {d['after']})" for d in audit["dtype_changes"]]))
            
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Original Raw Dataset (First 15 rows)**")
            st.dataframe(raw_df.head(15), use_container_width=True)
        with c2:
            st.markdown("**Cleaned Dataset (First 15 rows)**")
            st.dataframe(cleaned_df.head(15), use_container_width=True)
            
    # Tab 4: Stage Logs & Failure Audit
    with tab_pipeline:
        st.markdown("### ⚙️ Multi-Agent Stage Logs & Research Failure Log")
        
        with st.expander("📊 Deterministic Statistical Evidence Package (Full Dataset)", expanded=False):
            if st.session_state.evidence_package_text:
                st.markdown(st.session_state.evidence_package_text)
            else:
                st.write("No evidence package generated.")
                
        with st.expander("🕵️ Agent 1 — Domain Detector Report", expanded=False):
            st.markdown(st.session_state.agent_outputs.get("Domain Detector", "No output."))
            
        with st.expander("🧹 Agent 2 — Cleaner Code & Execution Details", expanded=False):
            st.markdown(st.session_state.agent_outputs.get("Cleaner", "No output."))
            if st.session_state.cleaning_code:
                st.code(st.session_state.cleaning_code, language="python")
            if st.session_state.cleaning_stdout:
                st.code(st.session_state.cleaning_stdout)
            if st.session_state.cleaning_error:
                st.error(st.session_state.cleaning_error)
                
        with st.expander("💡 Agent 3 — Candidate Insight Generator Output", expanded=False):
            st.markdown(st.session_state.agent_outputs.get("Insight Generator", "No output."))
            
        with st.expander("📐 Agent 4 — Statistical Validation Report", expanded=False):
            st.markdown(st.session_state.agent_outputs.get("Validator", "No output."))
            
        with st.expander("🛡️ Agent 5 — Verifier & Causal Guardrail Report", expanded=False):
            st.markdown(st.session_state.agent_outputs.get("Verifier", "No output."))
            
        with st.expander("📑 Research Failure & Downgraded Claims Log", expanded=False):
            if os.path.exists("failure_log.json"):
                with open("failure_log.json", "r", encoding="utf-8") as f:
                    fl_data = json.load(f)
                st.json(fl_data)
            else:
                st.write("No failures logged yet.")

    # Tab 5: Download Center
    with tab_download:
        st.markdown("### 📥 Export Analytical Artifacts")
        d1, d2, d3 = st.columns(3)
        
        with d1:
            with st.container(border=True):
                st.markdown("##### 📊 Cleaned Dataset (CSV)")
                st.download_button(
                    "📥 Download Cleaned CSV",
                    data=cleaned_df.to_csv(index=False).encode('utf-8'),
                    file_name="cleaned_dataset.csv",
                    mime="text/csv",
                    use_container_width=True
                )
                
        with d2:
            with st.container(border=True):
                st.markdown("##### 📝 Executive Report (.md)")
                st.download_button(
                    "📥 Download Executive Report (.md)",
                    data=st.session_state.agent_outputs["Chairman"].encode('utf-8'),
                    file_name="executive_insights_report.md",
                    mime="text/markdown",
                    use_container_width=True
                )
                
        with d3:
            with st.container(border=True):
                st.markdown("##### 🔬 Evidence Package (.txt)")
                st.download_button(
                    "📥 Download Evidence Package",
                    data=st.session_state.evidence_package_text.encode('utf-8') if st.session_state.evidence_package_text else b"",
                    file_name="statistical_evidence_package.txt",
                    mime="text/plain",
                    use_container_width=True
                )
                
        st.markdown("##### Tabular Insights Summary:")
        insights_df = parse_insights_to_df(st.session_state.agent_outputs["Chairman"], st.session_state.claim_evaluations)
        st.dataframe(insights_df, use_container_width=True)
