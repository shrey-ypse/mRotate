# ⚡ mRotate AI

<div align="center">

### **Multi-agent Reasoning, Observational Testing, and Analytical Traceability Engine**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io)
[![Multi-Agent Architecture](https://img.shields.io/badge/Architecture-Neuro--Symbolic%20Multi--Agent-6366F1.svg)](#-architecture-overview)
[![Statistical Engine](https://img.shields.io/badge/Engine-Deterministic%20Scipy%20%26%20Numpy-22C55E.svg)](#-deterministic-evidence-engine)
[![Tests](https://img.shields.io/badge/Unit%20Tests-13%20Passing-success.svg)](#-automated-testing--benchmarking)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

*An enterprise-grade, publishable neuro-symbolic framework pairing constrained LLMs with deterministic mathematical evidence to eliminate hallucinations, enforce causal guardrails, and automate structured data intelligence.*

[Architecture](#-architecture-overview) • [Key Innovations](#-core-innovations) • [Empirical Benchmarks](#-cross-domain-empirical-benchmarks) • [Quickstart](#-quickstart) • [Citation](#-citation)

</div>

---

## 📖 Overview

Standard Large Language Models (LLMs) frequently hallucinate numerical statistics, confabulate calculations, and commit causal fallacies (confusing correlation with causation) when analyzing tabular data. Furthermore, context window limitations force standard AI data systems to inspect only the first few rows of a dataset—inducing **Context Truncation Bias**.

**mRotate** solves these fundamental flaws through a **Neuro-Symbolic Multi-Agent Pipeline**:
> *"LLMs propose and interpret. Deterministic code calculates and evidences. Validator agents check. Verifier agents challenge. Chairman synthesizes."*

---

## 🏛️ Architecture Overview

mRotate operates as a sequential rotation of specialized agents and deterministic verification layers:

```mermaid
graph TD
    A[Raw Structured Dataset] --> B[🕵️ Agent 1: Domain & Schema Detector]
    B --> C[🧹 Agent 2: Autonomous Code Cleaner]
    C --> D[⚙️ Local Isolated Python Execution Sandbox]
    D --> E[📊 Deterministic Evidence Engine]
    D --> F[🔬 Multi-Strategy Smart Sampler]
    
    E -->|Full-Population Chi-Square, ANOVA & Cross-Tabs| G[Structured Evidence Package]
    F -->|Random Baseline + High-Z Outliers + Category Reps| H[Rich Hybrid Context]
    
    G --> I[💡 Agent 3: Candidate Insight Generator]
    H --> I
    
    I --> J[📐 Agent 4: Statistical Evidence Validator]
    J --> K[🛡️ Agent 5: Verifier & Causal Guardrail Auditor]
    K --> L[📑 Structured Claim Evaluator & Failure Logger]
    L --> M[👑 Agent 6: Executive Chairman Synthesizer]
    
    M --> N[📊 Streamlit Enterprise Console & Traceability Drawers]
    M --> O[💬 Interactive Data Q&A Chat with Session Memory]
```

---

## 🚀 Core Innovations

### 1. 📊 Deterministic Evidence Engine (`evidence_engine.py`)
Rather than allowing LLMs to approximate statistics, mRotate computes exact population-wide metrics:
* **Categorical × Categorical Cross-Tabs:** Computes contingency tables, group percentage rates, and **Pearson’s Chi-Square ($\chi^2$) tests of independence** with exact $p$-values.
* **Categorical × Numerical Group Differences:** Automatically executes **Two-Sample $t$-tests** (for binary groups) and **One-Way ANOVA** (for multi-class groups).
* **Numerical × Numerical Correlations:** Computes Pearson correlation coefficients ($r$) with two-tailed significance.

### 2. 🔬 Multi-Strategy Smart Sampling (`sampler.py`)
To prevent **Context Truncation Bias** (relying on naive `df.head(10)` previews), mRotate synthesizes a 3-tier representative slice:
1. **Uniform Random Baseline ($N=50$):** Captures the general global distribution.
2. **Statistical Outlier Isolation:** Scans all numerical columns using **Z-scores ($|Z| > 2.5$)** and **Interquartile Range Bounds ($1.5 \times \text{IQR}$)**, isolating extreme anomalies with explanatory diagnostic tags.
3. **Stratified Category Representation:** Slices 1–2 representative rows across every unique class to ensure minority sub-groups appear in the LLM prompt.

### 3. 🛡️ Causal Language Guardrails (`guardrails.py`)
* Algorithmically audits analytical text for unsupported causal assertions (*"causes"*, *"drives"*, *"leads to"*, *"guarantees"*).
* Automatically softens causal overreach into rigorous observational phrasing (*"is associated with"*, *"shows an elevated rate of"*).
* Classifies claims with deterministic status badges: `🟢 SUPPORTED`, `🟡 HYPOTHESIS`, `🔴 UNSUPPORTED`.

### 4. 💬 Grounded Conversational Q&A (`chat_agent.py`)
* Features a dedicated conversational agent with sliding-window session memory.
* Answers user queries strictly grounded in the **Deterministic Evidence Package**, citing exact sample sizes ($N$), percentages, and $p$-values.

---

## 📊 Cross-Domain Empirical Benchmarks

mRotate was stress-tested across **5 distinct enterprise domains** via an automated benchmarking harness (`benchmark_suite.py`):

| Domain | Population ($N$) | Features | Cross-Tabs | Significant ($p < 0.05$) | Group Tests | Outliers Tagged | Status |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Finance & Fraud Detection** | 2,000 | 5 | 3 | 1 | 3 | 3 | ✅ Pass |
| **Retail & E-commerce** | 1,500 | 6 | 1 | 1 | 6 | 8 | ✅ Pass |
| **Healthcare & Clinical** | 1,200 | 6 | 1 | 1 | 6 | 7 | ✅ Pass |
| **HR Analytics & Attrition** | 1,470 | 6 | 3 | 2 | 6 | 8 | ✅ Pass |
| **Logistics & Supply Chain** | 1,800 | 6 | 1 | 1 | 6 | 9 | ✅ Pass |

---

## ⚙️ Quickstart

### Prerequisites
* Python 3.10 or higher
* Google AI Studio (Gemini) API Key or OpenRouter API Key

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/shrey-ypse/mRotate.git
cd mRotate

# 2. Create and activate a virtual environment
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Configuration
Create a `.env` file in the root directory:
```env
GEMINI_API_KEY=your_google_ai_studio_key_here
OPENROUTER_API_KEY=your_openrouter_key_here
```

### Launch the Application

```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 🧪 Automated Testing & Benchmarking

Run the complete 13-test automated test suite:
```bash
python -m unittest discover -p "test_*.py"
```

Run the 5-domain empirical benchmark script:
```bash
python benchmark_suite.py
```

---

## 📂 Project Structure

```
mRotate/
├── app.py                  # Streamlit enterprise dashboard & UI explorer
├── agents.py               # 6-Agent prompt templates & orchestrators
├── evidence_engine.py      # Deterministic math engine (Chi-Square, ANOVA, t-tests)
├── sampler.py              # Multi-strategy sampling (Random + Outliers + Stratified)
├── guardrails.py           # Causal language auditor & claim evaluator
├── chat_agent.py           # Grounded interactive dataset Q&A agent
├── utils.py                # API routing, cleaning diff audits & local sandbox
├── benchmark_suite.py      # 5-domain automated benchmark harness
├── test_v1_1_hardening.py  # Statistical engine unit tests
├── test_v2_sampler.py      # Sampling engine unit tests
├── test_v2_suite.py        # Chat & benchmark unit tests
├── requirements.txt        # Python dependency list
├── .gitignore              # Environment & secret exclusions
└── README.md               # Project documentation
```

---

## 📜 Citation

If you use **mRotate** in your research or academic publications, please cite:

```bibtex
@software{mrotate2026,
  author = {Shreyas},
  title = {mRotate: Multi-agent Reasoning, Observational Testing, and Analytical Traceability Engine},
  year = {2026},
  url = {https://github.com/shrey-ypse/mRotate}
}
```

---

<div align="center">
Developed with ❤️ by Shreyas | Open-source for research & enterprise data intelligence.
</div>
