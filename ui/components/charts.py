"""
Chart components for the Streamlit UI.
"""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def plot_price_chart(df: pd.DataFrame, title: str = "Price History"):
    """Plot basic interactive candlestick chart."""
    if df.empty:
        return go.Figure()
        
    fig = go.Figure(data=[go.Candlestick(
        x=df.index,
        open=df['Open'],
        high=df['High'],
        low=df['Low'],
        close=df['Close'],
        name="Price"
    )])
    
    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Price (USD)",
        template="plotly_dark",
        xaxis_rangeslider_visible=False,
        height=500
    )
    
    return fig

def plot_technical_analysis(df: pd.DataFrame, indicators: dict):
    """Plot candlestick with SMA, Bollinger Bands, and RSI subplot."""
    if df.empty:
        return go.Figure()
        
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, 
                        vertical_spacing=0.03, subplot_titles=('Price & Trend', 'RSI (14)'),
                        row_width=[0.2, 0.7])
                        
    # Candlestick
    fig.add_trace(go.Candlestick(
        x=df.index, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'],
        name="Price"
    ), row=1, col=1)
    
    # Optional overlays if data available
    if 'SMA_50' in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df['SMA_50'], line=dict(color='orange', width=1.5), name="SMA 50"), row=1, col=1)
    if 'SMA_200' in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df['SMA_200'], line=dict(color='blue', width=1.5), name="SMA 200"), row=1, col=1)
        
    # Bollinger Bands
    # Assuming the df has these or we calculate them on the fly for the chart
    
    # RSI Subplot
    if 'RSI_14' in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df['RSI_14'], line=dict(color='purple', width=1.5), name="RSI"), row=2, col=1)
        # Add overbought/oversold lines
        fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)
        
    fig.update_layout(
        template="plotly_dark",
        xaxis_rangeslider_visible=False,
        height=700,
        showlegend=True
    )
    
    return fig

def plot_risk_drawdown(df: pd.DataFrame):
    """Plot underwater (drawdown) chart."""
    if df.empty or 'Close' not in df:
        return go.Figure()
        
    prices = df['Close']
    cummax = prices.cummax()
    drawdown = (prices - cummax) / cummax
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=drawdown.index, 
        y=drawdown, 
        fill='tozeroy',
        fillcolor='rgba(255,0,0,0.3)',
        line=dict(color='red', width=1.5),
        name="Drawdown"
    ))
    
    fig.update_layout(
        title="Historical Drawdown",
        yaxis_title="Drawdown (%)",
        yaxis_tickformat='.1%',
        template="plotly_dark",
        height=400
    )
    
    return fig
