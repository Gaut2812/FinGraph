"""
Unit tests for pure tool functions (market data, TA, risk).
"""

import pytest
import pandas as pd
import numpy as np

from app.tools.market_data import get_market_data, get_historical_data
from app.tools.technical_analysis import calculate_indicators
from app.tools.risk_analysis import calculate_risk_metrics

# We use NVDA as a test fixture since it's the main example
TEST_TICKER = "NVDA"

def test_market_data_tool():
    """Test fetching and structuring basic market data."""
    result = get_market_data(TEST_TICKER)
    
    # Check that we got a valid object and populated fields
    assert result.ticker == TEST_TICKER
    assert result.current_price > 0
    assert result.volume > 0
    assert result.market_cap > 0
    
    # Check returns exist
    assert hasattr(result, "return_1m")

def test_technical_analysis_tool():
    """Test calculation of technical indicators."""
    # Fetch some real data to pass into the TA tool
    # Using 2 years to ensure we have enough data for 200 SMA
    df = get_historical_data(TEST_TICKER, period="2y")
    assert not df.empty, "Failed to fetch historical data for test"
    
    indicators = calculate_indicators(df)
    
    # Check trends
    assert indicators.sma_20 is not None
    assert indicators.sma_50 is not None
    assert indicators.sma_200 is not None
    
    # Check momentum
    assert indicators.rsi is not None
    assert 0 <= indicators.rsi <= 100
    assert indicators.macd is not None
    
    # Check volatility
    assert indicators.bollinger_upper is not None
    assert indicators.atr is not None
    
    # Check signals
    assert indicators.trend_direction in ["bullish", "bearish", "neutral"]
    assert isinstance(indicators.signals, list)

def test_risk_analysis_tool():
    """Test risk metric calculations."""
    metrics = calculate_risk_metrics(TEST_TICKER, period="2y")
    
    # Check standard risk measures
    assert metrics.annualized_volatility is not None
    assert metrics.annualized_volatility > 0
    
    assert metrics.max_drawdown is not None
    assert metrics.max_drawdown <= 0  # Drawdown should be negative or zero
    
    # Check risk adjusted returns
    assert metrics.sharpe_ratio is not None
    
    # Check beta relative to SPY
    assert metrics.beta is not None
    
    assert metrics.risk_level in ["low", "moderate", "high", "very_high"]
    assert len(metrics.risk_summary) > 0
