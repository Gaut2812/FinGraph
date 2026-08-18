"""
FinGraph — Data Models & Schemas

Defines the shared LangGraph state (TypedDict) and all Pydantic models
used for structured data exchange between agents and tools.
"""

from __future__ import annotations

from typing import Annotated, Any, Optional
from typing_extensions import TypedDict

from pydantic import BaseModel, Field
from langgraph.graph.message import add_messages


# =============================================================================
# LangGraph Shared State
# =============================================================================

class FinancialState(TypedDict):
    """
    Shared state passed through the LangGraph workflow.

    Each agent reads from and writes to specific keys.
    The `messages` field uses LangGraph's add_messages reducer
    to append rather than overwrite.
    """

    # ── Input ─────────────────────────────────────────────────────────
    query: str                              # Original user query
    ticker: str                             # Extracted ticker symbol (e.g. "NVDA")
    time_horizon: str                       # e.g. "6-12 months"

    # ── Planner Output ────────────────────────────────────────────────
    tasks: list[str]                        # Ordered task list from planner

    # ── Market Data Agent Output ──────────────────────────────────────
    market_data: dict[str, Any]             # Current price, volume, market cap, etc.

    # ── Quant Agent Output ────────────────────────────────────────────
    technical_indicators: dict[str, Any]    # SMA, RSI, MACD, Bollinger, etc.

    # ── Research Agent Output ─────────────────────────────────────────
    fundamentals: dict[str, Any]            # Revenue, margins, growth metrics
    research_documents: list[dict[str, Any]]  # RAG-retrieved document chunks

    # ── Risk Agent Output ─────────────────────────────────────────────
    risk_metrics: dict[str, Any]            # Volatility, drawdown, Sharpe, Beta

    # ── Evidence & Control ────────────────────────────────────────────
    evidence_sufficient: bool               # Evidence Checker verdict
    evidence_gaps: list[str]                # What data is missing
    iteration_count: int                    # Feedback loop counter (max 3)

    # ── Synthesizer Output ────────────────────────────────────────────
    final_analysis: str                     # Generated research report (markdown)
    confidence_score: float                 # 0–100 confidence in the analysis
    decision: str                           # "bullish" | "bearish" | "neutral"
    decision_evidence: list[dict[str, Any]]  # "Ask Why?" evidence trail

    # ── Metadata ──────────────────────────────────────────────────────
    messages: Annotated[list, add_messages]  # LangGraph message history
    errors: list[str]                        # Error log from any agent


# =============================================================================
# Pydantic Models — Structured Agent Outputs
# =============================================================================

class MarketDataResult(BaseModel):
    """Output from the Market Data Agent."""

    ticker: str
    company_name: str = ""
    sector: str = ""
    industry: str = ""

    # Price data
    current_price: float = 0.0
    previous_close: float = 0.0
    open_price: float = 0.0
    day_high: float = 0.0
    day_low: float = 0.0
    price_change: float = 0.0
    price_change_pct: float = 0.0

    # Volume
    volume: int = 0
    avg_volume: int = 0

    # Market metrics
    market_cap: float = 0.0
    pe_ratio: Optional[float] = None
    forward_pe: Optional[float] = None
    pb_ratio: Optional[float] = None
    ps_ratio: Optional[float] = None
    ev_to_ebitda: Optional[float] = None
    dividend_yield: Optional[float] = None

    # 52-week range
    fifty_two_week_high: float = 0.0
    fifty_two_week_low: float = 0.0

    # Returns
    return_1d: Optional[float] = None
    return_1w: Optional[float] = None
    return_1m: Optional[float] = None
    return_3m: Optional[float] = None
    return_6m: Optional[float] = None
    return_1y: Optional[float] = None
    return_ytd: Optional[float] = None

    # Financial highlights
    revenue: Optional[float] = None
    revenue_growth: Optional[float] = None
    gross_margins: Optional[float] = None
    operating_margins: Optional[float] = None
    profit_margins: Optional[float] = None
    eps: Optional[float] = None
    eps_growth: Optional[float] = None
    free_cash_flow: Optional[float] = None


class TechnicalSignal(BaseModel):
    """A single technical analysis signal."""

    indicator: str          # e.g. "RSI", "MACD", "SMA_50"
    value: float            # Current value
    signal: str             # "bullish" | "bearish" | "neutral"
    description: str        # Human-readable explanation


class TechnicalIndicators(BaseModel):
    """Output from the Quantitative Analysis Agent."""

    # Trend indicators
    sma_20: Optional[float] = None
    sma_50: Optional[float] = None
    sma_200: Optional[float] = None
    ema_12: Optional[float] = None
    ema_26: Optional[float] = None

    # Momentum
    rsi: Optional[float] = None
    macd: Optional[float] = None
    macd_signal: Optional[float] = None
    macd_histogram: Optional[float] = None
    stochastic_k: Optional[float] = None
    stochastic_d: Optional[float] = None
    williams_r: Optional[float] = None
    adx: Optional[float] = None

    # Volatility
    bollinger_upper: Optional[float] = None
    bollinger_middle: Optional[float] = None
    bollinger_lower: Optional[float] = None
    atr: Optional[float] = None
    historical_volatility: Optional[float] = None

    # Volume
    obv: Optional[float] = None
    volume_sma: Optional[float] = None

    # Aggregate signals
    trend_direction: str = "neutral"    # "bullish" | "bearish" | "neutral"
    momentum_signal: str = "neutral"
    volatility_regime: str = "normal"   # "low" | "normal" | "high"
    signals: list[TechnicalSignal] = Field(default_factory=list)


class RiskMetrics(BaseModel):
    """Output from the Risk Agent."""

    # Volatility
    daily_volatility: Optional[float] = None
    annualized_volatility: Optional[float] = None

    # Drawdown
    max_drawdown: Optional[float] = None
    max_drawdown_duration_days: Optional[int] = None
    current_drawdown: Optional[float] = None

    # Risk-adjusted returns
    sharpe_ratio: Optional[float] = None
    sortino_ratio: Optional[float] = None

    # Market comparison
    beta: Optional[float] = None
    alpha: Optional[float] = None
    correlation_sp500: Optional[float] = None

    # Value at Risk
    var_95: Optional[float] = None   # 1-day VaR at 95% confidence
    var_99: Optional[float] = None   # 1-day VaR at 99% confidence
    cvar_95: Optional[float] = None  # Conditional VaR (Expected Shortfall)

    # Overall assessment
    risk_level: str = "moderate"    # "low" | "moderate" | "high" | "very_high"
    risk_summary: str = ""


class ResearchDocument(BaseModel):
    """A retrieved document chunk from the RAG pipeline."""

    source: str = ""          # e.g. "10-K 2024", "10-Q Q3 2024"
    title: str = ""
    content: str = ""
    page_number: Optional[int] = None
    relevance_score: float = 0.0
    filing_date: str = ""


class EvidenceItem(BaseModel):
    """A single piece of evidence supporting or contradicting the analysis."""

    claim: str                  # What is being claimed
    evidence_type: str          # "technical" | "fundamental" | "risk" | "research"
    supports: bool              # True if supports the overall thesis
    data_point: str             # The specific data backing this
    confidence: float = 0.0     # 0–1 confidence in this evidence


class AnalysisReport(BaseModel):
    """Final structured analysis report."""

    ticker: str
    company_name: str = ""
    analysis_date: str = ""
    time_horizon: str = ""

    # Verdicts
    decision: str = "neutral"        # "bullish" | "bearish" | "neutral"
    confidence_score: float = 0.0    # 0–100

    # Report sections (markdown)
    executive_summary: str = ""
    technical_outlook: str = ""
    fundamental_analysis: str = ""
    risk_assessment: str = ""
    key_risks: list[str] = Field(default_factory=list)
    conclusion: str = ""

    # Evidence trail for "Ask Why?"
    evidence: list[EvidenceItem] = Field(default_factory=list)

    # Full markdown report
    full_report: str = ""

    # Disclaimer
    disclaimer: str = (
        "DISCLAIMER: This analysis is generated by an AI system for research "
        "and educational purposes only. It does NOT constitute financial advice, "
        "investment recommendations, or a solicitation to buy or sell any "
        "securities. Past performance does not guarantee future results. Always "
        "consult a qualified financial advisor before making investment decisions."
    )
