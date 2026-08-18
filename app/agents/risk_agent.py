"""
Risk Analysis Agent

Responsible for calculating risk metrics.
"""

import logging

from app.models.schemas import FinancialState
from app.tools.risk_analysis import calculate_risk_metrics

logger = logging.getLogger(__name__)

def risk_agent(state: FinancialState) -> dict:
    """Agent node that performs risk analysis."""
    ticker = state.get("ticker")
    if not ticker:
        return {"errors": state.get("errors", []) + ["No ticker provided to Risk Agent"]}
        
    logger.info(f"Risk Agent analyzing {ticker}")
    
    try:
        metrics = calculate_risk_metrics(ticker, period="2y")
        
        return {
            "risk_metrics": metrics.model_dump()
        }
    except Exception as e:
        logger.error(f"Error in Risk Agent: {e}")
        return {
            "errors": state.get("errors", []) + [f"Risk Agent error: {e}"]
        }
