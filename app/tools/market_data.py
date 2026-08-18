"""
Market Data Tools

Wraps yfinance to fetch and structure market data.
"""

import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import logging

from app.models.schemas import MarketDataResult

logger = logging.getLogger(__name__)

def get_current_price(ticker: str) -> dict:
    """Fetch current price and basic stats."""
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        
        # Determine the best current price key
        current_price = info.get("currentPrice", info.get("regularMarketPrice", 0.0))
        previous_close = info.get("previousClose", 0.0)
        
        price_change = current_price - previous_close if current_price and previous_close else 0.0
        price_change_pct = (price_change / previous_close) * 100 if previous_close else 0.0

        return {
            "current_price": current_price,
            "previous_close": previous_close,
            "open_price": info.get("open", 0.0),
            "day_high": info.get("dayHigh", 0.0),
            "day_low": info.get("dayLow", 0.0),
            "price_change": price_change,
            "price_change_pct": price_change_pct,
            "volume": info.get("volume", 0),
            "avg_volume": info.get("averageVolume", 0),
        }
    except Exception as e:
        logger.error(f"Error fetching current price for {ticker}: {e}")
        return {}

def get_historical_data(ticker: str, period: str = "1y", interval: str = "1d") -> pd.DataFrame:
    """Fetch historical OHLCV data."""
    try:
        stock = yf.Ticker(ticker)
        history = stock.history(period=period, interval=interval)
        if history.empty:
            logger.warning(f"No historical data returned for {ticker}")
        return history
    except Exception as e:
        logger.error(f"Error fetching historical data for {ticker}: {e}")
        return pd.DataFrame()

def get_company_info(ticker: str) -> dict:
    """Fetch comprehensive company info."""
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        
        return {
            "ticker": ticker.upper(),
            "company_name": info.get("shortName", info.get("longName", "")),
            "sector": info.get("sector", ""),
            "industry": info.get("industry", ""),
            "market_cap": info.get("marketCap", 0.0),
            "pe_ratio": info.get("trailingPE"),
            "forward_pe": info.get("forwardPE"),
            "pb_ratio": info.get("priceToBook"),
            "ps_ratio": info.get("priceToSalesTrailing12Months"),
            "ev_to_ebitda": info.get("enterpriseToEbitda"),
            "dividend_yield": info.get("dividendYield"),
            "fifty_two_week_high": info.get("fiftyTwoWeekHigh", 0.0),
            "fifty_two_week_low": info.get("fiftyTwoWeekLow", 0.0),
            # Financials summary often available in info
            "revenue": info.get("totalRevenue"),
            "revenue_growth": info.get("revenueGrowth"),
            "gross_margins": info.get("grossMargins"),
            "operating_margins": info.get("operatingMargins"),
            "profit_margins": info.get("profitMargins"),
            "eps": info.get("trailingEps"),
            "eps_growth": info.get("earningsQuarterlyGrowth"),
            "free_cash_flow": info.get("freeCashflow"),
        }
    except Exception as e:
        logger.error(f"Error fetching company info for {ticker}: {e}")
        return {"ticker": ticker.upper()}

def calculate_returns(df: pd.DataFrame) -> dict:
    """Calculate returns over standard periods from daily historical data."""
    returns = {}
    if df.empty or len(df) < 2:
        return returns
        
    try:
        latest_price = df['Close'].iloc[-1]
        
        # Calculate returns if enough data points exist (approximate trading days)
        def get_return(days):
            if len(df) > days:
                old_price = df['Close'].iloc[-days]
                return (latest_price / old_price) - 1
            return None

        returns["return_1d"] = get_return(1)
        returns["return_1w"] = get_return(5)
        returns["return_1m"] = get_return(21)
        returns["return_3m"] = get_return(63)
        returns["return_6m"] = get_return(126)
        returns["return_1y"] = get_return(252)
        
        # YTD Return
        current_year = df.index[-1].year
        ytd_data = df[df.index.year == current_year]
        if not ytd_data.empty and len(ytd_data) > 0:
            # Get the last close of the previous year or the first close of the current year
            prev_year_data = df[df.index.year < current_year]
            if not prev_year_data.empty:
                ytd_start_price = prev_year_data['Close'].iloc[-1]
            else:
                ytd_start_price = ytd_data['Close'].iloc[0]
            returns["return_ytd"] = (latest_price / ytd_start_price) - 1

    except Exception as e:
        logger.error(f"Error calculating returns: {e}")
        
    return returns

def get_market_data(ticker: str) -> MarketDataResult:
    """Aggregates all market data into the structured schema."""
    info_dict = get_company_info(ticker)
    price_dict = get_current_price(ticker)
    
    # Fetch 1y data for returns
    hist_df = get_historical_data(ticker, period="1y")
    returns_dict = calculate_returns(hist_df)
    
    # Merge all dicts
    merged = {**info_dict, **price_dict, **returns_dict}
    
    return MarketDataResult(**merged)
