"""
Market Data Agent

Responsible for fetching all current and historical market data 
using the market_data tool. No LLM used here, just data collection.
"""

import logging

from app.models.schemas import FinancialState
from app.tools.market_data import get_market_data

logger = logging.getLogger(__name__)

def market_data_agent(state: FinancialState) -> dict:
    """Agent node that fetches market data."""
    ticker = state.get("ticker")
    if not ticker:
        return {"errors": state.get("errors", []) + ["No ticker provided to Market Data Agent"]}
        
    logger.info(f"Market Data Agent fetching data for {ticker}")
    
    try:
        market_data_result = get_market_data(ticker)
        
        return {
            "market_data": market_data_result.model_dump()
        }
    except Exception as e:
        logger.error(f"Error in Market Data Agent: {e}")
        return {
            "errors": state.get("errors", []) + [f"Market Data Agent error: {e}"]
        }
