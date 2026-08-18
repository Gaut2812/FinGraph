"""
LangGraph Workflow Definition

Wires all agents together into a multi-agent system.
"""

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from app.models.schemas import FinancialState
from app.agents.planner import planner_agent
from app.agents.market_agent import market_data_agent
from app.agents.quant_agent import quant_analysis_agent
from app.agents.risk_agent import risk_agent
from app.agents.synthesizer import synthesizer_agent
from app.agents.research_agent import research_agent
from app.agents.evidence_checker import evidence_checker
from app.graph.router import route_after_evidence_check

def create_graph():
    """Create and compile the LangGraph workflow."""
    
    workflow = StateGraph(FinancialState)

    # Add nodes
    workflow.add_node("planner", planner_agent)
    workflow.add_node("market_agent", market_data_agent)
    workflow.add_node("research_agent", research_agent)
    workflow.add_node("quant_agent", quant_analysis_agent)
    workflow.add_node("risk_agent", risk_agent)
    workflow.add_node("evidence_checker", evidence_checker)
    workflow.add_node("synthesizer", synthesizer_agent)

    # Define edges
    workflow.set_entry_point("planner")

    # Parallel branches after planner
    workflow.add_edge("planner", "market_agent")
    workflow.add_edge("planner", "research_agent")

    # Sequential within branches
    workflow.add_edge("market_agent", "quant_agent")

    # Converge at risk agent
    workflow.add_edge("quant_agent", "risk_agent")
    workflow.add_edge("research_agent", "risk_agent")

    # Evidence check with feedback loop
    workflow.add_edge("risk_agent", "evidence_checker")
    workflow.add_conditional_edges(
        "evidence_checker",
        route_after_evidence_check,
        {
            "synthesizer": "synthesizer",
            "research_agent": "research_agent",
            "end": END
        }
    )

    workflow.add_edge("synthesizer", END)

    # Compile with memory for state persistence
    return workflow.compile(checkpointer=MemorySaver())

# Expose compiled graph
graph = create_graph()
