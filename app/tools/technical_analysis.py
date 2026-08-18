"""
Quantitative Technical Analysis Tools

Calculates technical indicators using the 'ta' library.
"""

import pandas as pd
import ta
import numpy as np
import logging

from app.models.schemas import TechnicalIndicators, TechnicalSignal

logger = logging.getLogger(__name__)

def calculate_indicators(df: pd.DataFrame) -> TechnicalIndicators:
    """Calculate all technical indicators for the given OHLCV DataFrame."""
    if df.empty or len(df) < 200:
        logger.warning("Not enough data to calculate all indicators (need at least 200 periods)")
    
    # We need a copy to avoid SettingWithCopyWarning
    df_ta = df.copy()

    indicators = {}
    signals = []
    
    try:
        # Trend
        if len(df_ta) >= 20:
            df_ta['SMA_20'] = ta.trend.SMAIndicator(df_ta['Close'], window=20).sma_indicator()
            indicators['sma_20'] = df_ta['SMA_20'].iloc[-1] if not pd.isna(df_ta['SMA_20'].iloc[-1]) else None
            
        if len(df_ta) >= 50:
            df_ta['SMA_50'] = ta.trend.SMAIndicator(df_ta['Close'], window=50).sma_indicator()
            indicators['sma_50'] = df_ta['SMA_50'].iloc[-1] if not pd.isna(df_ta['SMA_50'].iloc[-1]) else None
            
        if len(df_ta) >= 200:
            df_ta['SMA_200'] = ta.trend.SMAIndicator(df_ta['Close'], window=200).sma_indicator()
            indicators['sma_200'] = df_ta['SMA_200'].iloc[-1] if not pd.isna(df_ta['SMA_200'].iloc[-1]) else None
            
        if len(df_ta) >= 26:
            df_ta['EMA_12'] = ta.trend.EMAIndicator(df_ta['Close'], window=12).ema_indicator()
            df_ta['EMA_26'] = ta.trend.EMAIndicator(df_ta['Close'], window=26).ema_indicator()
            indicators['ema_12'] = df_ta['EMA_12'].iloc[-1] if not pd.isna(df_ta['EMA_12'].iloc[-1]) else None
            indicators['ema_26'] = df_ta['EMA_26'].iloc[-1] if not pd.isna(df_ta['EMA_26'].iloc[-1]) else None

        # Momentum
        if len(df_ta) >= 14:
            df_ta['RSI_14'] = ta.momentum.RSIIndicator(df_ta['Close'], window=14).rsi()
            indicators['rsi'] = df_ta['RSI_14'].iloc[-1] if not pd.isna(df_ta['RSI_14'].iloc[-1]) else None
            
            # Stochastic
            stoch = ta.momentum.StochasticOscillator(df_ta['High'], df_ta['Low'], df_ta['Close'], window=14, smooth_window=3)
            df_ta['stoch_k'] = stoch.stoch()
            df_ta['stoch_d'] = stoch.stoch_signal()
            indicators['stochastic_k'] = df_ta['stoch_k'].iloc[-1] if not pd.isna(df_ta['stoch_k'].iloc[-1]) else None
            indicators['stochastic_d'] = df_ta['stoch_d'].iloc[-1] if not pd.isna(df_ta['stoch_d'].iloc[-1]) else None
                
            # Williams %R
            willr = ta.momentum.WilliamsRIndicator(df_ta['High'], df_ta['Low'], df_ta['Close'], lbp=14).williams_r()
            indicators['williams_r'] = willr.iloc[-1] if not pd.isna(willr.iloc[-1]) else None
                 
            # ADX
            adx_ind = ta.trend.ADXIndicator(df_ta['High'], df_ta['Low'], df_ta['Close'], window=14)
            df_ta['adx'] = adx_ind.adx()
            indicators['adx'] = df_ta['adx'].iloc[-1] if not pd.isna(df_ta['adx'].iloc[-1]) else None

        if len(df_ta) >= 34: # MACD default lengths
            macd = ta.trend.MACD(df_ta['Close'], window_slow=26, window_fast=12, window_sign=9)
            indicators['macd'] = macd.macd().iloc[-1] if not pd.isna(macd.macd().iloc[-1]) else None
            indicators['macd_signal'] = macd.macd_signal().iloc[-1] if not pd.isna(macd.macd_signal().iloc[-1]) else None
            indicators['macd_histogram'] = macd.macd_diff().iloc[-1] if not pd.isna(macd.macd_diff().iloc[-1]) else None

        # Volatility
        if len(df_ta) >= 20:
            bbands = ta.volatility.BollingerBands(df_ta['Close'], window=20, window_dev=2)
            indicators['bollinger_lower'] = bbands.bollinger_lband().iloc[-1] if not pd.isna(bbands.bollinger_lband().iloc[-1]) else None
            indicators['bollinger_middle'] = bbands.bollinger_mavg().iloc[-1] if not pd.isna(bbands.bollinger_mavg().iloc[-1]) else None
            indicators['bollinger_upper'] = bbands.bollinger_hband().iloc[-1] if not pd.isna(bbands.bollinger_hband().iloc[-1]) else None
                
        if len(df_ta) >= 14:
            atr = ta.volatility.AverageTrueRange(df_ta['High'], df_ta['Low'], df_ta['Close'], window=14)
            indicators['atr'] = atr.average_true_range().iloc[-1] if not pd.isna(atr.average_true_range().iloc[-1]) else None
            
        # Historical Volatility (annualized, 20-day)
        if len(df_ta) >= 20:
            returns = np.log(df_ta['Close'] / df_ta['Close'].shift(1))
            hist_vol = returns.rolling(window=20).std() * np.sqrt(252)
            indicators['historical_volatility'] = hist_vol.iloc[-1] if not pd.isna(hist_vol.iloc[-1]) else None

        # Volume
        obv = ta.volume.OnBalanceVolumeIndicator(df_ta['Close'], df_ta['Volume'])
        indicators['obv'] = obv.on_balance_volume().iloc[-1] if not pd.isna(obv.on_balance_volume().iloc[-1]) else None
        
        if len(df_ta) >= 20:
            df_ta['VOL_SMA_20'] = ta.trend.SMAIndicator(df_ta['Volume'], window=20).sma_indicator()
            indicators['volume_sma'] = df_ta['VOL_SMA_20'].iloc[-1] if not pd.isna(df_ta['VOL_SMA_20'].iloc[-1]) else None

        # --- Generate Signals ---
        latest_price = df_ta['Close'].iloc[-1]
        
        # Trend Signals
        trend_direction = "neutral"
        if indicators.get('sma_50') and indicators.get('sma_200'):
            if indicators['sma_50'] > indicators['sma_200']:
                trend_direction = "bullish"
                if latest_price > indicators['sma_50']:
                    signals.append(TechnicalSignal(
                        indicator="SMA", 
                        value=latest_price, 
                        signal="bullish", 
                        description="Price above SMA50 and SMA50 above SMA200 (Golden Cross regime)"
                    ))
            elif indicators['sma_50'] < indicators['sma_200']:
                trend_direction = "bearish"
                if latest_price < indicators['sma_50']:
                    signals.append(TechnicalSignal(
                        indicator="SMA", 
                        value=latest_price, 
                        signal="bearish", 
                        description="Price below SMA50 and SMA50 below SMA200 (Death Cross regime)"
                    ))

        # Momentum Signals
        momentum_signal = "neutral"
        if indicators.get('rsi'):
            rsi_val = indicators['rsi']
            if rsi_val > 70:
                momentum_signal = "bearish" # Overbought
                signals.append(TechnicalSignal(
                    indicator="RSI", value=rsi_val, signal="bearish", description="RSI is overbought (>70)"
                ))
            elif rsi_val < 30:
                momentum_signal = "bullish" # Oversold
                signals.append(TechnicalSignal(
                    indicator="RSI", value=rsi_val, signal="bullish", description="RSI is oversold (<30)"
                ))
                
        if indicators.get('macd_histogram'):
            if indicators['macd_histogram'] > 0:
                signals.append(TechnicalSignal(
                    indicator="MACD", value=indicators['macd_histogram'], signal="bullish", description="MACD Histogram is positive"
                ))
                if momentum_signal == "neutral":
                    momentum_signal = "bullish"
            elif indicators['macd_histogram'] < 0:
                signals.append(TechnicalSignal(
                    indicator="MACD", value=indicators['macd_histogram'], signal="bearish", description="MACD Histogram is negative"
                ))
                if momentum_signal == "neutral":
                    momentum_signal = "bearish"

        # Volatility Regime
        volatility_regime = "normal"
        if indicators.get('bollinger_upper') and indicators.get('bollinger_lower') and indicators.get('bollinger_middle'):
            bb_width = (indicators['bollinger_upper'] - indicators['bollinger_lower']) / indicators['bollinger_middle']
            # Simple heuristic, ideally compared to historical BB width
            if bb_width > 0.15: # Arbitrary threshold for high vol
                volatility_regime = "high"
            elif bb_width < 0.05:
                volatility_regime = "low"
                
            if latest_price > indicators['bollinger_upper']:
                 signals.append(TechnicalSignal(
                    indicator="Bollinger", value=latest_price, signal="bearish", description="Price breached upper Bollinger Band"
                ))
            elif latest_price < indicators['bollinger_lower']:
                signals.append(TechnicalSignal(
                    indicator="Bollinger", value=latest_price, signal="bullish", description="Price breached lower Bollinger Band"
                ))

        indicators['trend_direction'] = trend_direction
        indicators['momentum_signal'] = momentum_signal
        indicators['volatility_regime'] = volatility_regime
        indicators['signals'] = signals

    except Exception as e:
        logger.error(f"Error calculating technical indicators: {e}")

    return TechnicalIndicators(**indicators)
