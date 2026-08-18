"""
Quantitative Analysis Agent

Responsible for calculating technical indicators and determining signals.
"""

import logging

from app.models.schemas import FinancialState
from app.tools.market_data import get_historical_data
from app.tools.technical_analysis import calculate_indicators

logger = logging.getLogger(__name__)

def quant_analysis_agent(state: FinancialState) -> dict:
    """Agent node that performs technical analysis."""
    ticker = state.get("ticker")
    if not ticker:
        return {"errors": state.get("errors", []) + ["No ticker provided to Quant Agent"]}
        
    logger.info(f"Quant Agent analyzing {ticker}")
    
    try:
        # We need historical data to calculate indicators
        df = get_historical_data(ticker, period="2y")
        
        if df.empty:
            return {"errors": state.get("errors", []) + ["Quant Agent: Failed to fetch historical data for analysis"]}
            
        indicators = calculate_indicators(df)
        
        return {
            "technical_indicators": indicators.model_dump()
        }
    except Exception as e:
        logger.error(f"Error in Quant Agent: {e}")
        return {
            "errors": state.get("errors", []) + [f"Quant Agent error: {e}"]
        }
