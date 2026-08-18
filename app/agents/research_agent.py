"""
Financial Research Agent

Fetches fundamental data and performs RAG on SEC filings.
"""

import json
import logging
from langchain_core.messages import SystemMessage, HumanMessage

from app.models.schemas import FinancialState
from app.tools.market_data import get_company_info
from app.rag.retriever import retrieve_relevant_context, format_context_for_llm
from app.config import get_llm

logger = logging.getLogger(__name__)

RESEARCH_PROMPT = """You are a Fundamental Financial Analyst.
Analyze the provided company fundamentals and recent SEC filing excerpts.

Produce a JSON object summarizing the company's fundamental health:
{
    "revenue_trend": "<description>",
    "margin_analysis": "<description>",
    "growth_drivers": "<description>",
    "competitive_position": "<description>",
    "overall_fundamental_health": "strong" | "stable" | "weak"
}

Important: ONLY return the JSON object, nothing else.
"""

def research_agent(state: FinancialState) -> dict:
    """Agent node that performs fundamental analysis and RAG."""
    ticker = state.get("ticker")
    query = state.get("query", "")
    
    if not ticker:
        return {"errors": state.get("errors", []) + ["No ticker provided to Research Agent"]}
        
    logger.info(f"Research Agent analyzing {ticker}")
    
    try:
        # 1. Get fundamental metrics
        fundamentals_raw = get_company_info(ticker)
        
        # 2. Perform RAG
        # We use the user's query as the search vector, plus a generic fundamental query
        rag_query = f"{query} revenue risks margins growth"
        retrieved_docs = retrieve_relevant_context(rag_query, ticker, k=5)
        
        context_str = format_context_for_llm(retrieved_docs)
        
        # 3. Analyze with LLM
        llm = get_llm()
        
        prompt_data = {
            "metrics": fundamentals_raw,
            "sec_filings_excerpts": context_str
        }
        
        messages = [
            SystemMessage(content=RESEARCH_PROMPT),
            HumanMessage(content=json.dumps(prompt_data))
        ]
        
        response = llm.invoke(messages)
        content = response.content.strip()
        
        if content.startswith("```json"):
            content = content[7:-3]
        elif content.startswith("```"):
            content = content[3:-3]
            
        parsed_fundamentals = json.loads(content)
        
        return {
            "fundamentals": parsed_fundamentals,
            "research_documents": [doc.model_dump() for doc in retrieved_docs]
        }
        
    except Exception as e:
        logger.error(f"Error in Research Agent: {e}")
        return {
            "errors": state.get("errors", []) + [f"Research Agent error: {e}"]
        }
