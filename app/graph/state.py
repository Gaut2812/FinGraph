"""
Graph State Utilities

Re-exports the FinancialState TypedDict for convenience and provides
any state-related utility functions.
"""

from app.models.schemas import FinancialState

# FinancialState is the source of truth for the graph state.
# We import it here so that the graph module can easily reference it.
