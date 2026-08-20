import streamlit as st
from utils import call_openrouter_api

# Default Model configuration
MODEL_DEFAULTS = {
    "domain_detector": "google/gemma-4-31b-it:free",
    "cleaner": "google/gemma-4-31b-it:free",
    "insight_generator": "meta-llama/llama-3.3-70b-instruct:free",
    "validator": "deepseek/deepseek-v4-flash:free",
    "verifier": "nvidia/nemotron-3-super-120b-a12b:free",
    "chairman": "google/gemma-4-31b-it:free"
}

# User-requested models from prompt
USER_MODELS = {
    "domain_detector": "google/gemma-4-31b-it:free",
    "cleaner": "google/gemma-4-31b-it:free",
    "insight_generator": "meta-llama/llama-3.3-70b-instruct:free",
    "validator": "deepseek/deepseek-v4-flash:free",
    "verifier": "nvidia/nemotron-3-super-120b-a12b:free",
    "chairman": "google/gemma-4-31b-it:free"
}

# Fallbacks list (using ONLY verified, active free models on OpenRouter)
FALLBACKS = {
    "google/gemma-4-31b-it:free": ["google/gemma-4-26b-a4b-it:free", "meta-llama/llama-3.2-3b-instruct:free", "deepseek/deepseek-v4-flash:free"],
    "google/gemma-4-26b-a4b-it:free": ["meta-llama/llama-3.2-3b-instruct:free", "deepseek/deepseek-v4-flash:free"],
    "meta-llama/llama-3.3-70b-instruct:free": ["meta-llama/llama-3.2-3b-instruct:free", "deepseek/deepseek-v4-flash:free"],
    "deepseek/deepseek-v4-flash:free": ["meta-llama/llama-3.2-3b-instruct:free", "google/gemma-4-26b-a4b-it:free"],
    "nvidia/nemotron-3-super-120b-a12b:free": ["nvidia/nemotron-3-nano-30b-a3b:free", "nvidia/nemotron-nano-9b-v2:free", "meta-llama/llama-3.2-3b-instruct:free"]
}

class BaseAgent:
    """Base class for all data analysis agents."""
    def __init__(self, name: str, model: str, fallbacks: list = None):
        self.name = name
        self.model = model
        self.fallbacks = fallbacks or []
        self.system_prompt = ""

    def run(self, user_prompt: str, openrouter_key: str = None, gemini_key: str = None, use_gemini_direct: bool = False):
        if use_gemini_direct and gemini_key:
            from utils import call_gemini_api
            # Use gemini-2.5-flash (free up to 15 RPM)
            gemini_model = "gemini-2.5-flash"
            if "1.5-pro" in self.model.lower() or "gemini-pro" in self.model.lower():
                gemini_model = "gemini-1.5-pro"
            
            return call_gemini_api(
                system_prompt=self.system_prompt,
                user_prompt=user_prompt,
                api_key=gemini_key,
                model_name=gemini_model
            )
        else:
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_prompt}
            ]
            return call_openrouter_api(
                model_name=self.model,
                messages=messages,
                api_key=openrouter_key,
                fallback_models=self.fallbacks
            )

class DomainDetectorAgent(BaseAgent):
    def __init__(self, model: str = USER_MODELS["domain_detector"], fallbacks=None):
        fb = fallbacks or FALLBACKS.get(model, ["google/gemma-4-26b-a4b-it:free", "meta-llama/llama-3.2-3b-instruct:free"])
        super().__init__("Domain Detector", model, fb)
        self.system_prompt = (
            "You are a Senior Data Architect and Domain Expert.\n"
            "Your role is to analyze a dataset's metadata summary (including schema, types, stats, and a sample of rows) and:\n"
            "1. Detect the logical business domain of the dataset (e.g., e-commerce, healthcare, finance, HR analytics, social media, logistics, etc.).\n"
            "2. Identify the Primary Target / Outcome Variable (if one exists, e.g. Attrition, Fraud, Churn, Revenue) and key feature groups.\n"
            "3. Identify all data quality defects, anomalies, missing values, duplicated records, logical errors, or type mismatches.\n"
            "Provide your analysis in a structured, clean Markdown report with actionable domain context."
        )

class CleanerAgent(BaseAgent):
    def __init__(self, model: str = USER_MODELS["cleaner"], fallbacks=None):
        fb = fallbacks or FALLBACKS.get(model, ["qwen/qwen3-coder:free", "google/gemma-4-26b-a4b-it:free", "meta-llama/llama-3.2-3b-instruct:free"])
        super().__init__("Cleaner", model, fb)
        self.system_prompt = (
            "You are a Senior Data Engineer. Your task is to clean a dataset based on its summary statistics and identified issues.\n"
            "You must output two things:\n"
            "1. A clean, bulleted changelog of each cleaning decision and step (e.g., 'Dropped constant columns [EmployeeCount, Over18]', 'Imputed missing ages with median').\n"
            "2. A single Python script block wrapped inside ```python and ``` code block containing the executable pandas cleaning code.\n\n"
            "CRITICAL GUIDELINES FOR THE CODE BLOCK:\n"
            "- The script runs in a local environment where a pandas DataFrame variable `df` is already loaded and defined.\n"
            "- Your code must modify the variable `df` and store the final cleaned dataframe back in `df` (e.g. `df = df.dropna()`).\n"
            "- Do NOT attempt to read files (do NOT use `pd.read_csv`, `open()`, etc.). The data is already loaded in `df`.\n"
            "- Do NOT export files (do NOT use `df.to_csv`, `df.to_excel`, etc.).\n"
            "- Drop redundant/constant columns (columns with only 1 unique value across all rows).\n"
            "- Standardize categorical string columns (strip whitespace, unify casing).\n"
            "- Handle missing values: fill numeric missing values with median/mean, fill categorical missing values with mode or 'Unknown'.\n"
            "- Convert column types: cast dates using standard `pd.to_datetime(df['col'], errors='coerce')`.\n"
            "- Drop exact duplicate rows.\n"
            "- Ensure the python code is syntactically correct, self-contained, and has no interactive/input blocking prompts."
        )

class InsightGeneratorAgent(BaseAgent):
    def __init__(self, model: str = USER_MODELS["insight_generator"], fallbacks=None):
        fb = fallbacks or FALLBACKS.get(model, ["meta-llama/llama-3.2-3b-instruct:free", "deepseek/deepseek-v4-flash:free"])
        super().__init__("Insight Generator", model, fb)
        self.system_prompt = (
            "You are a Principal Business Intelligence Analyst.\n"
            "You will receive a DETERMINISTIC STATISTICAL EVIDENCE PACKAGE computed directly from the full cleaned population dataset.\n"
            "Your role is to propose the top 5 high-impact candidate business insights grounded STRICTLY in this statistical evidence.\n\n"
            "MANDATORY GUIDELINES:\n"
            "- Cite exact numbers, sample sizes (N), group percentages, and p-values from the evidence package. Never fabricate or extrapolate numbers.\n"
            "- Observational Language: Use observational terms ('is associated with', 'shows an elevated rate of') rather than causal terms ('causes', 'drives', 'leads to').\n"
            "- For each insight, output:\n"
            "  1. ### Insight [N]: [Title]\n"
            "  2. **Key Finding**: Clear description of the pattern or difference.\n"
            "  3. **Statistical Support**: Exact numbers, sample counts (N), rates, and statistical test results from the evidence package.\n"
            "  4. **Actionable Recommendation**: Practical next step for leadership.\n\n"
            "- At the end of your response, output a ```json code block containing an array of structured objects for all 5 insights:\n"
            "```json\n"
            "[\n"
            "  {\n"
            "    \"title\": \"Insight Title\",\n"
            "    \"variables\": [\"Var1\", \"Var2\"],\n"
            "    \"claim_type\": \"association\",\n"
            "    \"cited_metrics\": \"Exact percentages and sample size from text\",\n"
            "    \"finding\": \"One-sentence summary of finding\"\n"
            "  }\n"
            "]\n"
            "```"
        )

class ValidatorAgent(BaseAgent):
    def __init__(self, model: str = USER_MODELS["validator"], fallbacks=None):
        fb = fallbacks or FALLBACKS.get(model, ["meta-llama/llama-3.2-3b-instruct:free", "google/gemma-4-26b-a4b-it:free"])
        super().__init__("Validator", model, fb)
        self.system_prompt = (
            "You are a Senior Statistician and Quantitative Auditor.\n"
            "Your role is to cross-verify the 5 candidate business insights against the deterministic statistical evidence package.\n"
            "For each insight:\n"
            "1. Check if the cited numbers (sample sizes N, percentages, test statistics, p-values) exactly match the calculated evidence package.\n"
            "2. Evaluate Evidence Strength: STRONG (large sample, verified significant test p<0.05), MODERATE (observed difference, moderate sample), or WEAK (insufficient evidence/no test).\n"
            "3. Assign Analytical Status:\n"
            "   - SUPPORTED: The claim is mathematically proven by the full-dataset cross-tabulations or statistical tests.\n"
            "   - HYPOTHESIS: An interesting observational pattern exists, but evidence is insufficient to establish a definitive conclusion.\n"
            "   - UNSUPPORTED: The claim is not backed by the evidence package or misrepresents the numbers.\n"
            "4. Provide an audit explanation with exact calculations.\n\n"
            "Format your response in a clean Markdown report with a dedicated audit section for each insight."
        )

class VerifierAgent(BaseAgent):
    def __init__(self, model: str = USER_MODELS["verifier"], fallbacks=None):
        fb = fallbacks or FALLBACKS.get(model, ["nvidia/nemotron-3-nano-30b-a3b:free", "meta-llama/llama-3.2-3b-instruct:free"])
        super().__init__("Verifier", model, fb)
        self.system_prompt = (
            "You are a Senior AI Safety, Fact-Checking, and Methodology Auditor.\n"
            "Your role is to challenge the proposed insights and the validator's audit to eliminate hallucinations and logical overreach.\n"
            "Specifically screen for:\n"
            "1. Causal Fallacies: Flag any claims that assert 'X causes Y', 'X drives Y', or 'X is responsible for Y' from observational data.\n"
            "2. Sample Generalization: Flag when a sub-group observation is treated as a universal population truth.\n"
            "3. Hallucinated Entities: Verify that all columns and metrics actually exist in the schema.\n"
            "4. Language Softening: Provide softened, scientifically accurate rephrasings for any overreaching claims.\n\n"
            "Provide a structured Verifier Report with Grounding Status, Causal Language Flags, and Required Caveats."
        )

class ChairmanAgent(BaseAgent):
    def __init__(self, model: str = USER_MODELS["chairman"], fallbacks=None):
        fb = fallbacks or FALLBACKS.get(model, ["google/gemma-4-26b-a4b-it:free", "meta-llama/llama-3.2-3b-instruct:free"])
        super().__init__("Chairman", model, fb)
        self.system_prompt = (
            "You are the Executive Chairman of the AI Insights Board.\n"
            "Your role is to synthesize findings from all previous steps (Domain Detector, Cleaner, Evidence Engine, Insight Generator, Validator, and Verifier) into a final, executive-grade report.\n\n"
            "CRITICAL SYNTHESIS RULES:\n"
            "1. Only present SUPPORTED and qualified HYPOTHESIS insights. Never present UNSUPPORTED claims as facts.\n"
            "2. For every insight, clearly display:\n"
            "   - **Status Badge**: [SUPPORTED / HYPOTHESIS / UNSUPPORTED]\n"
            "   - **Evidence Strength**: [STRONG / MODERATE / WEAK]\n"
            "   - **Key Finding**: (In observational, non-causal language)\n"
            "   - **Deterministic Statistical Support**: (Exact sample sizes N, rates, test statistics, and p-values)\n"
            "   - **Strategic Recommendation**: (Actionable decision advice with appropriate caveats)\n"
            "3. Include a Data Quality & Cleaning Audit section documenting exact shape changes and transformations.\n"
            "4. Include an Actionable Leadership Roadmap.\n\n"
            "Ensure the tone is authoritative, mathematically grounded, and transparent regarding uncertainties."
        )

