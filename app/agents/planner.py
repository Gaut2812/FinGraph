"""
Query Planner Agent

Responsible for parsing the user query, extracting the ticker and time horizon,
and generating a plan of action.
"""

import json
import logging
from langchain_core.messages import SystemMessage, HumanMessage

from app.models.schemas import FinancialState
from app.config import get_llm

logger = logging.getLogger(__name__)

PLANNER_PROMPT = """You are the Lead Financial Planner Agent.
Your job is to parse the user's research request, extract the target ticker symbol, 
determine the time horizon, and lay out a list of tasks for the research team.

Return a JSON object with the following keys:
- "ticker": The stock ticker symbol (e.g., "NVDA", "AAPL"). Must be a valid US ticker.
- "time_horizon": The requested time horizon (e.g., "6-12 months", "short-term", "long-term"). 
- "tasks": A list of string tasks that the system needs to perform.

Example output:
{
    "ticker": "NVDA",
    "time_horizon": "6-12 months",
    "tasks": [
        "Fetch current market data and returns",
        "Calculate technical indicators (SMA, RSI, MACD, etc.)",
        "Analyze fundamental data and recent filings",
        "Assess risk profile including volatility and drawdown",
        "Synthesize findings into a final report"
    ]
}

Important: ONLY return the JSON object, nothing else.
"""

def planner_agent(state: FinancialState) -> dict:
    """Agent node that parses the query and plans tasks."""
    query = state.get("query", "")
    logger.info(f"Planner Agent starting for query: '{query}'")
    
    llm = get_llm()
    
    messages = [
        SystemMessage(content=PLANNER_PROMPT),
        HumanMessage(content=query)
    ]
    
    try:
        response = llm.invoke(messages)
        # Attempt to parse JSON
        content = response.content.strip()
        if content.startswith("```json"):
            content = content[7:-3]
        elif content.startswith("```"):
            content = content[3:-3]
            
        parsed = json.loads(content)
        
        return {
            "ticker": parsed.get("ticker", "").upper(),
            "time_horizon": parsed.get("time_horizon", "Not specified"),
            "tasks": parsed.get("tasks", []),
        }
    except Exception as e:
        logger.error(f"Error in Planner Agent: {e}")
        return {
            "errors": state.get("errors", []) + [f"Planner error: {e}"]
        }
