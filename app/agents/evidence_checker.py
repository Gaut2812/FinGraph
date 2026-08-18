"""
Evidence Checker Agent

Acts as a quality gate before the final synthesis.
Ensures all required data is present and checks for glaring contradictions.
"""

import json
import logging
from langchain_core.messages import SystemMessage, HumanMessage

from app.models.schemas import FinancialState
from app.config import get_llm

logger = logging.getLogger(__name__)

EVIDENCE_PROMPT = """You are the Evidence Quality Checker.
Your job is to review the data collected by the Research, Quant, and Risk agents.
You must determine if there is sufficient evidence to generate a final investment report.

Return a JSON object with:
{
    "evidence_sufficient": true | false,
    "evidence_gaps": ["<gap 1>", "<gap 2>"] // empty if sufficient
}

Reasons to mark false (insufficient):
- Missing fundamental data (revenue, margins)
- Missing technical indicators
- Missing risk metrics
- Extreme contradictions without context (e.g. Quant says VERY BULLISH, but Fundamentals show bankrupt company)

Important: ONLY return the JSON object.
"""

def evidence_checker(state: FinancialState) -> dict:
    """Agent node that validates evidence."""
    logger.info("Evidence Checker analyzing state")
    
    # Increment iteration count
    current_iter = state.get("iteration_count", 0) + 1
    
    # Fast-fail heuristics
    gaps = []
    if not state.get("market_data"):
        gaps.append("Market data is missing.")
    if not state.get("technical_indicators"):
        gaps.append("Technical indicators are missing.")
    if not state.get("risk_metrics"):
        gaps.append("Risk metrics are missing.")
        
    if gaps:
        return {
            "evidence_sufficient": False,
            "evidence_gaps": gaps,
            "iteration_count": current_iter
        }
    
    # LLM check
    llm = get_llm()
    
    context = {
        "ticker": state.get("ticker"),
        "market_data_summary": {k: v for k, v in state.get("market_data", {}).items() if "return" in k or "price" in k},
        "trend_direction": state.get("technical_indicators", {}).get("trend_direction"),
        "fundamental_health": state.get("fundamentals", {}).get("overall_fundamental_health"),
        "risk_level": state.get("risk_metrics", {}).get("risk_level")
    }
    
    messages = [
        SystemMessage(content=EVIDENCE_PROMPT),
        HumanMessage(content=f"Current state summary:\n{json.dumps(context, indent=2)}")
    ]
    
    try:
        response = llm.invoke(messages)
        content = response.content.strip()
        if content.startswith("```json"):
            content = content[7:-3]
        elif content.startswith("```"):
            content = content[3:-3]
            
        parsed = json.loads(content)
        
        return {
            "evidence_sufficient": parsed.get("evidence_sufficient", True),
            "evidence_gaps": parsed.get("evidence_gaps", []),
            "iteration_count": current_iter
        }
        
    except Exception as e:
        logger.error(f"Error in Evidence Checker: {e}")
        # Default to proceeding if the LLM fails, to avoid infinite loops
        return {
            "evidence_sufficient": True,
            "evidence_gaps": [f"Checker LLM failed: {e}"],
            "iteration_count": current_iter
        }
