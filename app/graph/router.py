"""
Conditional routing functions for LangGraph edges.
"""

from typing import Literal
import logging

from app.models.schemas import FinancialState
from app.config import get_settings

logger = logging.getLogger(__name__)

def route_after_evidence_check(state: FinancialState) -> Literal["synthesizer", "research_agent", "end"]:
    """
    Decides whether to proceed to synthesis or loop back to research based on evidence.
    """
    settings = get_settings()
    
    # Check if there are critical errors that should abort the graph
    if state.get("errors") and len(state["errors"]) >= 5:
        logger.error("Too many errors, aborting to END")
        return "end"
        
    iteration_count = state.get("iteration_count", 0)
    
    if state.get("evidence_sufficient", True):
        logger.info(f"Evidence sufficient after {iteration_count} iterations, proceeding to synthesis.")
        return "synthesizer"
        
    if iteration_count >= settings.max_evidence_iterations:
        logger.warning(f"Max evidence iterations ({settings.max_evidence_iterations}) reached. Forcing synthesis.")
        return "synthesizer"
        
    logger.info(f"Evidence insufficient. Looping back to research. Iteration: {iteration_count + 1}")
    return "research_agent"
