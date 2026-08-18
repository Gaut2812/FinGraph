"""
Report Synthesizer Agent

Takes the output from all previous agents and uses the LLM to generate 
a comprehensive, structured final report.
"""

import json
import logging
from langchain_core.messages import SystemMessage, HumanMessage

from app.models.schemas import FinancialState, AnalysisReport
from app.config import get_llm
from datetime import datetime

logger = logging.getLogger(__name__)

SYNTHESIZER_PROMPT = """You are the Lead Financial Analyst and Report Synthesizer.
You have been provided with comprehensive data about a stock, including market data,
technical analysis, fundamental research, and risk metrics.

Your task is to synthesize this information into a cohesive, professional investment research report.

Output a JSON object that strictly adheres to the following structure:
{
    "decision": "bullish" | "bearish" | "neutral",
    "confidence_score": <float between 0 and 100>,
    "executive_summary": "<Markdown string>",
    "technical_outlook": "<Markdown string>",
    "fundamental_analysis": "<Markdown string>",
    "risk_assessment": "<Markdown string>",
    "key_risks": ["<risk 1>", "<risk 2>"],
    "conclusion": "<Markdown string>",
    "evidence": [
        {
            "claim": "<The specific claim made>",
            "evidence_type": "technical" | "fundamental" | "risk" | "research",
            "supports": true | false,
            "data_point": "<The exact data point supporting this>",
            "confidence": <float between 0 and 1>
        }
    ]
}

Make the markdown sections detailed and analytical. DO NOT invent data; only use what is provided in the state.
Important: ONLY return the JSON object, nothing else.
"""

def synthesizer_agent(state: FinancialState) -> dict:
    """Agent node that generates the final report."""
    logger.info("Synthesizer Agent generating final report")
    
    llm = get_llm()
    
    # We pass the relevant state to the LLM
    context = {
        "ticker": state.get("ticker"),
        "time_horizon": state.get("time_horizon"),
        "market_data": state.get("market_data", {}),
        "technical_indicators": state.get("technical_indicators", {}),
        "fundamentals": state.get("fundamentals", {}),
        "risk_metrics": state.get("risk_metrics", {}),
        "research_documents": state.get("research_documents", []),
    }
    
    messages = [
        SystemMessage(content=SYNTHESIZER_PROMPT),
        HumanMessage(content=f"Here is the data for {state.get('ticker')}:\n{json.dumps(context, indent=2)}")
    ]
    
    try:
        response = llm.invoke(messages)
        content = response.content.strip()
        if content.startswith("```json"):
            content = content[7:-3]
        elif content.startswith("```"):
            content = content[3:-3]
            
        parsed = json.loads(content)
        
        # Build the full report markdown
        ticker = state.get('ticker', 'Unknown')
        company_name = context['market_data'].get('company_name', ticker)
        date = datetime.now().strftime('%Y-%m-%d')
        
        full_report = f"""# {ticker} — Financial Analysis Report
**Company:** {company_name} | **Date:** {date} | **Horizon:** {state.get('time_horizon', 'N/A')}

## Executive Summary
{parsed.get('executive_summary', '')}

## Technical Outlook
{parsed.get('technical_outlook', '')}

## Fundamental Analysis
{parsed.get('fundamental_analysis', '')}

## Risk Assessment
{parsed.get('risk_assessment', '')}

### Key Risks
"""
        for risk in parsed.get('key_risks', []):
            full_report += f"- {risk}\n"
            
        full_report += f"\n## Conclusion\n{parsed.get('conclusion', '')}\n"
        
        # Create AnalysisReport object just to validate structure, but we return dict to state
        report_obj = AnalysisReport(
            ticker=ticker,
            company_name=company_name,
            analysis_date=date,
            time_horizon=state.get('time_horizon', 'N/A'),
            decision=parsed.get('decision', 'neutral'),
            confidence_score=parsed.get('confidence_score', 0.0),
            executive_summary=parsed.get('executive_summary', ''),
            technical_outlook=parsed.get('technical_outlook', ''),
            fundamental_analysis=parsed.get('fundamental_analysis', ''),
            risk_assessment=parsed.get('risk_assessment', ''),
            key_risks=parsed.get('key_risks', []),
            conclusion=parsed.get('conclusion', ''),
            evidence=parsed.get('evidence', []),
            full_report=full_report
        )
        
        return {
            "final_analysis": full_report,
            "confidence_score": report_obj.confidence_score,
            "decision": report_obj.decision,
            "decision_evidence": [e.model_dump() for e in report_obj.evidence]
        }
        
    except Exception as e:
        logger.error(f"Error in Synthesizer Agent: {e}")
        return {
            "errors": state.get("errors", []) + [f"Synthesizer error: {e}"]
        }
