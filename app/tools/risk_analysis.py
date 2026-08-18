"""
Risk Analysis Tools

Calculates risk metrics: Volatility, Drawdown, Sharpe, Beta, VaR.
"""

import pandas as pd
import numpy as np
import yfinance as yf
import logging

from app.models.schemas import RiskMetrics
from app.config import get_settings

logger = logging.getLogger(__name__)

def calculate_drawdown(prices: pd.Series) -> tuple[float, float, int]:
    """Calculate max drawdown, current drawdown, and max drawdown duration."""
    cumulative_max = prices.cummax()
    drawdown = (prices - cumulative_max) / cumulative_max
    
    max_drawdown = drawdown.min()
    current_drawdown = drawdown.iloc[-1]
    
    # Calculate duration
    # Find the peak associated with max drawdown
    end_date = drawdown.idxmin()
    # If the max drawdown is 0 (i.e. always goes up), handle it
    if pd.isna(end_date):
        return 0.0, 0.0, 0
        
    start_date = prices.loc[:end_date].idxmax()
    duration_days = (end_date - start_date).days
    
    return max_drawdown, current_drawdown, duration_days

def calculate_var(returns: pd.Series, confidence: float = 0.95) -> float:
    """Historical Value at Risk."""
    if returns.empty:
        return 0.0
    return np.percentile(returns.dropna(), (1 - confidence) * 100)

def calculate_cvar(returns: pd.Series, confidence: float = 0.95) -> float:
    """Conditional Value at Risk (Expected Shortfall)."""
    if returns.empty:
        return 0.0
    var = calculate_var(returns, confidence)
    cvar = returns[returns <= var].mean()
    return cvar if not pd.isna(cvar) else 0.0

def calculate_risk_metrics(ticker: str, period: str = "2y") -> RiskMetrics:
    """Calculate comprehensive risk metrics for a ticker."""
    settings = get_settings()
    risk_free_rate = settings.risk_free_rate
    
    metrics = {}
    
    try:
        # Fetch data for target and benchmark (SPY)
        stock_df = yf.download(ticker, period=period, progress=False)
        spy_df = yf.download("SPY", period=period, progress=False)
        
        if stock_df.empty:
             logger.warning(f"No data for {ticker} risk calculation")
             return RiskMetrics()
             
        # yfinance download returns a MultiIndex DataFrame if multiple tickers, 
        # or a single level if one. Let's handle the column selection safely.
        stock_close = stock_df['Close'] if 'Close' in stock_df else stock_df.iloc[:, 0]
        
        if not spy_df.empty:
            spy_close = spy_df['Close'] if 'Close' in spy_df else spy_df.iloc[:, 0]
        else:
            spy_close = None

        # Calculate daily returns
        stock_returns = stock_close.pct_change().dropna()
        
        if stock_returns.empty:
            return RiskMetrics()

        # Volatility
        daily_volatility = stock_returns.std()
        annualized_volatility = daily_volatility * np.sqrt(252)
        metrics['daily_volatility'] = float(daily_volatility)
        metrics['annualized_volatility'] = float(annualized_volatility)

        # Drawdown
        max_dd, curr_dd, dd_dur = calculate_drawdown(stock_close)
        metrics['max_drawdown'] = float(max_dd)
        metrics['current_drawdown'] = float(curr_dd)
        metrics['max_drawdown_duration_days'] = int(dd_dur)

        # Risk-adjusted returns (assuming 252 trading days)
        daily_rf = risk_free_rate / 252
        excess_returns = stock_returns - daily_rf
        
        if daily_volatility > 0:
            sharpe_ratio = (excess_returns.mean() / daily_volatility) * np.sqrt(252)
            metrics['sharpe_ratio'] = float(sharpe_ratio)
            
            # Sortino
            downside_returns = excess_returns[excess_returns < 0]
            downside_vol = downside_returns.std()
            if downside_vol > 0:
                sortino_ratio = (excess_returns.mean() / downside_vol) * np.sqrt(252)
                metrics['sortino_ratio'] = float(sortino_ratio)

        # VaR
        metrics['var_95'] = float(calculate_var(stock_returns, 0.95))
        metrics['var_99'] = float(calculate_var(stock_returns, 0.99))
        metrics['cvar_95'] = float(calculate_cvar(stock_returns, 0.95))

        # Benchmark Comparisons
        if spy_close is not None:
            # Align dates
            aligned = pd.concat([stock_close, spy_close], axis=1, join='inner').pct_change().dropna()
            aligned.columns = ['Stock', 'Market']
            
            if not aligned.empty:
                covar = aligned.cov().iloc[0, 1]
                market_var = aligned['Market'].var()
                
                if market_var > 0:
                    beta = covar / market_var
                    metrics['beta'] = float(beta)
                    
                    # Alpha (Annualized)
                    # Alpha = R_portfolio - (R_f + Beta * (R_market - R_f))
                    stock_ann_return = aligned['Stock'].mean() * 252
                    market_ann_return = aligned['Market'].mean() * 252
                    alpha = stock_ann_return - (risk_free_rate + beta * (market_ann_return - risk_free_rate))
                    metrics['alpha'] = float(alpha)
                    
                # Correlation
                correlation = aligned['Stock'].corr(aligned['Market'])
                metrics['correlation_sp500'] = float(correlation)

        # Overall Risk Assessment Heuristic
        risk_level = "moderate"
        if annualized_volatility > 0.4 or (metrics.get('max_drawdown', 0) < -0.4):
            risk_level = "very_high"
        elif annualized_volatility > 0.3 or (metrics.get('max_drawdown', 0) < -0.25):
             risk_level = "high"
        elif annualized_volatility < 0.15 and (metrics.get('max_drawdown', 0) > -0.15):
             risk_level = "low"
             
        metrics['risk_level'] = risk_level
        metrics['risk_summary'] = f"The asset exhibits {risk_level.replace('_', ' ')} risk with an annualized volatility of {annualized_volatility:.1%} and a maximum drawdown of {max_dd:.1%}."

    except Exception as e:
        logger.error(f"Error calculating risk metrics for {ticker}: {e}")

    return RiskMetrics(**metrics)
