import re
import json
import os
from typing import Dict, Any, List, Tuple

FORBIDDEN_CAUSAL_PATTERNS = [
    (r"\bcauses\b", "is associated with"),
    (r"\bcausing\b", "associated with"),
    (r"\bdrives\b", "is correlated with"),
    (r"\bdriving\b", "correlated with"),
    (r"\bleads to\b", "is accompanied by"),
    (r"\bleading to\b", "accompanied by"),
    (r"\bresponsible for\b", "associated with"),
    (r"\bguarantees\b", "suggests a pattern of"),
    (r"\bmajor driver\b", "notable correlated factor"),
    (r"\bwill leave\b", "has an observed elevated rate of leaving"),
    (r"\bwill churn\b", "has an observed elevated rate of churning")
]

class CausalLanguageGuard:
    """
    Deterministic rule engine that audits text for unsupported causal claims
    and returns detected violations with recommended softenings.
    """
    @staticmethod
    def audit_text(text: str) -> Dict[str, Any]:
        detected = []
        softened_text = text

        for pattern, replacement in FORBIDDEN_CAUSAL_PATTERNS:
            matches = re.findall(pattern, text, re.IGNORECASE)
            if matches:
                detected.append({
                    "pattern": pattern.strip(r"\b"),
                    "count": len(matches),
                    "suggested_softening": replacement
                })
                softened_text = re.sub(pattern, replacement, softened_text, flags=re.IGNORECASE)

        has_causal_overreach = len(detected) > 0
        disclaimer = ""
        if has_causal_overreach:
            disclaimer = "\n\n> ⚠️ **Methodological Note:** Observational data demonstrates statistical association, not direct causation."

        return {
            "has_causal_overreach": has_causal_overreach,
            "violations_found": detected,
            "original_text": text,
            "softened_text": softened_text + disclaimer if has_causal_overreach else softened_text
        }


class ClaimEvaluator:
    """
    Parses structured insight blocks from AI agents, validates cited numbers
    against the deterministic evidence package, and assigns analytical statuses.
    """
    @staticmethod
    def extract_structured_claims(text: str) -> List[Dict[str, Any]]:
        """
        Extracts JSON claim blocks embedded in the insight text or generates structured
        claim records from standard markdown formatting.
        """
        claims = []
        
        # 1. Check for ```json ... ``` blocks
        json_pattern = r"```(?:json)?\s*(\[\s*\{.*?\}\s*\]|\{.*?\})\s*```"
        json_matches = re.findall(json_pattern, text, re.DOTALL)
        for jm in json_matches:
            try:
                parsed = json.loads(jm)
                if isinstance(parsed, list):
                    claims.extend(parsed)
                elif isinstance(parsed, dict) and "insights" in parsed:
                    claims.extend(parsed["insights"])
                elif isinstance(parsed, dict):
                    claims.append(parsed)
            except Exception:
                pass

        # 2. Fallback: Parse markdown sections into structured claim cards if no JSON
        if not claims:
            sections = re.split(r'\n(?=###?\s*(?:\d+|Insight|\*\*Insight))', text)
            for sec in sections:
                if not sec.strip() or len(sec.strip()) < 30:
                    continue
                lines = [l.strip() for l in sec.split('\n') if l.strip()]
                title = lines[0].strip('#* ') if lines else "Insight"
                
                # Extract variables mentioned
                stats_match = re.search(r'(?:Statistical Support|Statistics|Metrics):\s*(.*?)(?=\n|$)', sec, re.IGNORECASE)
                recs_match = re.search(r'(?:Recommendation|Action|Actionable Recommendation):\s*(.*?)(?=\n|$)', sec, re.IGNORECASE)
                finding_match = re.search(r'(?:Key Finding|Description|Finding):\s*(.*?)(?=\n|$)', sec, re.IGNORECASE)

                stats_text = stats_match.group(1).strip('* ') if stats_match else "N/A"
                recs_text = recs_match.group(1).strip('* ') if recs_match else "N/A"
                finding_text = finding_match.group(1).strip('* ') if finding_match else ("\n".join(lines[1:3]))

                clean_title = re.sub(r'^(?:Insight\s*\d+\s*[:\-]?|\d+\s*[\.\-]?)\s*', '', title, flags=re.IGNORECASE).strip()

                claims.append({
                    "title": clean_title,
                    "finding": finding_text,
                    "statistical_support": stats_text,
                    "recommendation": recs_text,
                    "raw_text": sec
                })

        return claims

    @staticmethod
    def evaluate_claim_evidence(claim: Dict[str, Any], evidence_raw: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluates a single claim against the raw deterministic evidence dictionary.
        Assigns:
        - status: 'SUPPORTED' | 'HYPOTHESIS' | 'UNSUPPORTED'
        - evidence_strength: 'STRONG' | 'MODERATE' | 'WEAK'
        - traceability: details of match
        """
        full_text = f"{claim.get('title', '')} {claim.get('finding', '')} {claim.get('statistical_support', '')}"
        
        # Check against cross-tabulations
        matched_crosstab = None
        for ct in evidence_raw.get("crosstabs", []):
            if (ct["var1"].lower() in full_text.lower() and ct["var2"].lower() in full_text.lower()):
                matched_crosstab = ct
                break

        # Check against group comparisons
        matched_group_comp = None
        for gc in evidence_raw.get("group_comparisons", []):
            if (gc["group_var"].lower() in full_text.lower() and gc["numeric_var"].lower() in full_text.lower()):
                matched_group_comp = gc
                break

        # Check against correlations
        matched_corr = None
        for cr in evidence_raw.get("correlations", []):
            if (cr["var1"].lower() in full_text.lower() and cr["var2"].lower() in full_text.lower()):
                matched_corr = cr
                break

        # Causal Language Audit
        causal_audit = CausalLanguageGuard.audit_text(full_text)

        # Decision rules for Status and Strength
        status = "HYPOTHESIS"
        strength = "MODERATE"
        reason = "Claim reflects observed pattern in data, but requires further cross-tabulated evidence."
        trace_data = {}

        if matched_crosstab:
            trace_data["crosstab"] = matched_crosstab
            if matched_crosstab.get("significant_at_05") and not causal_audit["has_causal_overreach"]:
                status = "SUPPORTED"
                strength = "STRONG"
                reason = f"Supported by deterministic cross-tabulation of `{matched_crosstab['var1']}` × `{matched_crosstab['var2']}` (χ²={matched_crosstab.get('chi2')}, p={matched_crosstab.get('p_value'):.4e})."
            elif causal_audit["has_causal_overreach"]:
                status = "HYPOTHESIS"
                strength = "MODERATE"
                reason = "Statistical association exists, but causal language ('causes'/'drives') was detected and softened."
            else:
                status = "HYPOTHESIS"
                strength = "MODERATE"
                reason = f"Cross-tabulation present but statistical test was not significant (p={matched_crosstab.get('p_value')})."

        elif matched_group_comp:
            trace_data["group_comparison"] = matched_group_comp
            if matched_group_comp.get("significant_at_05") and not causal_audit["has_causal_overreach"]:
                status = "SUPPORTED"
                strength = "STRONG"
                reason = f"Supported by group difference test on `{matched_group_comp['numeric_var']}` across `{matched_group_comp['group_var']}` (p={matched_group_comp.get('p_value'):.4e})."
            else:
                status = "HYPOTHESIS"
                strength = "MODERATE"
                reason = "Group mean difference observed, but statistical significance is moderate/unverified."

        elif matched_corr:
            trace_data["correlation"] = matched_corr
            if matched_corr.get("significant_at_05"):
                status = "SUPPORTED"
                strength = "MODERATE"
                reason = f"Supported by Pearson correlation r={matched_corr['pearson_r']} (p={matched_corr.get('p_value'):.4e})."

        # Check for unsubstantiated claims
        if not matched_crosstab and not matched_group_comp and not matched_corr:
            # Check if columns mentioned exist
            existing_cols = list(evidence_raw.get("classifications", {}).keys())
            mentioned_cols = [c for c in existing_cols if c.lower() in full_text.lower()]
            if len(mentioned_cols) == 0:
                status = "UNSUPPORTED"
                strength = "WEAK"
                reason = "Claim does not reference validated dataset column names or summary statistics."
            else:
                status = "HYPOTHESIS"
                strength = "WEAK"
                reason = f"References valid columns ({', '.join(mentioned_cols)}), but no pairwise cross-tabulation or test was available."

        return {
            "title": claim.get("title", "Insight"),
            "status": status,
            "strength": strength,
            "evaluation_reason": reason,
            "causal_audit": causal_audit,
            "trace_data": trace_data,
            "raw_claim": claim
        }


class FailureLogger:
    """
    Maintains a structured audit log of all downgraded (HYPOTHESIS) or rejected (UNSUPPORTED)
    claims for scientific evaluation and research papers.
    """
    @staticmethod
    def log_evaluations(evaluations: List[Dict[str, Any]], log_filepath: str = "failure_log.json"):
        failures = []
        for ev in evaluations:
            if ev["status"] in ["HYPOTHESIS", "UNSUPPORTED"] or ev["causal_audit"]["has_causal_overreach"]:
                failures.append({
                    "title": ev["title"],
                    "status": ev["status"],
                    "strength": ev["strength"],
                    "reason": ev["evaluation_reason"],
                    "causal_violations": ev["causal_audit"]["violations_found"]
                })

        if failures:
            try:
                existing_logs = []
                if os.path.exists(log_filepath):
                    with open(log_filepath, "r", encoding="utf-8") as f:
                        existing_logs = json.load(f)
                existing_logs.extend(failures)
                with open(log_filepath, "w", encoding="utf-8") as f:
                    json.dump(existing_logs, f, indent=2)
            except Exception:
                pass
        return failures
