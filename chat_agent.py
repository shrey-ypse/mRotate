import utils
import guardrails
from typing import List, Dict, Any

class DataChatAgent:
    """
    Specialized Conversational Agent that answers user questions about an uploaded
    dataset by grounding responses strictly in the Deterministic Evidence Package,
    schema metadata, and multi-strategy smart sample slices.
    """
    def __init__(self, model_name: str = "gemini-2.5-flash"):
        self.model_name = model_name
        self.system_prompt = (
            "You are MRotate AI — the Data Intelligence Q&A Assistant.\n"
            "Your role is to answer user questions about the uploaded dataset using STRICT GROUNDING in the provided "
            "DETERMINISTIC STATISTICAL EVIDENCE PACKAGE, Column Metadata, and Smart Sample Slices.\n\n"
            "MANDATORY GUIDELINES:\n"
            "1. Cite exact numbers: Whenever discussing patterns, quote exact sample sizes (N), percentages, means, medians, or p-values from the evidence package.\n"
            "2. Observational Language: Use observational terms ('is associated with', 'shows an elevated rate of') rather than causal claims ('causes', 'drives', 'leads to').\n"
            "3. Transparency on Missing Data: If the user asks about a variable, relationship, or sub-group that is NOT present in the dataset or evidence package, clearly state: 'This specific information is not present in the available dataset summary.'\n"
            "4. Keep answers concise, direct, and well-structured using markdown bullet points and bold highlights.\n"
            "5. If statistical tests (e.g. Chi-Square or t-test) are available for the question, mention whether the relationship was statistically significant (p < 0.05)."
        )

    def answer_question(
        self,
        user_query: str,
        chat_history: List[Dict[str, str]],
        evidence_text: str,
        df_summary_text: str,
        openrouter_key: str = None,
        gemini_key: str = None,
        use_gemini_direct: bool = True
    ) -> Dict[str, Any]:
        """
        Processes user query with sliding-window conversation memory and factual dataset grounding.
        """
        # Format recent conversation turns (last 6 messages max for token efficiency)
        recent_history = chat_history[-6:] if len(chat_history) > 6 else chat_history
        history_str = ""
        if recent_history:
            history_str = "### Recent Conversation History:\n" + "\n".join(
                [f"**{msg['role'].capitalize()}:** {msg['content']}" for msg in recent_history]
            ) + "\n\n"

        prompt = f"""{history_str}### Dataset Metadata & Schema Summary:
{df_summary_text}

### Deterministic Statistical Evidence Package (Full Population):
{evidence_text}

---
### User Question:
{user_query}

Please answer the user's question accurately, citing exact statistics from the evidence package above."""

        if use_gemini_direct and gemini_key:
            res = utils.call_gemini_api(
                system_prompt=self.system_prompt,
                user_prompt=prompt,
                api_key=gemini_key,
                model_name=self.model_name
            )
        else:
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt}
            ]
            res = utils.call_openrouter_api(
                model_name="google/gemma-4-31b-it:free",
                messages=messages,
                api_key=openrouter_key
            )

        if res.get("success"):
            # Apply causal language guardrail to the assistant response
            raw_response = res.get("content", "")
            audit = guardrails.CausalLanguageGuard.audit_text(raw_response)
            return {
                "success": True,
                "answer": audit["softened_text"],
                "has_causal_warning": audit["has_causal_overreach"],
                "violations": audit["violations_found"]
            }
        else:
            return {
                "success": False,
                "error": res.get("error", "Failed to generate answer.")
            }
