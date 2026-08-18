"""
FinGraph — Streamlit Dashboard

Main UI entry point for the Multi-Agent Financial Platform.
"""

import streamlit as st
import time
import requests
import pandas as pd
from datetime import datetime

from ui.components.charts import plot_price_chart, plot_technical_analysis, plot_risk_drawdown

# Page Config
st.set_page_config(
    page_title="FinGraph | AI Financial Research",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
<style>
    .report-card {
        background-color: #1E1E1E;
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 20px;
        border-left: 5px solid #00E676;
    }
    .metric-value {
        font-size: 24px;
        font-weight: bold;
    }
    .bullish { color: #00E676; }
    .bearish { color: #FF1744; }
    .neutral { color: #FFC400; }
</style>
""", unsafe_allow_html=True)

# API Endpoint
API_URL = "http://localhost:8000/api"

def run_analysis(query: str):
    """Start analysis job via FastAPI backend."""
    try:
        response = requests.post(f"{API_URL}/analyze", json={"query": query})
        response.raise_for_status()
        return response.json().get("job_id")
    except requests.exceptions.RequestException as e:
        st.error(f"Failed to connect to backend: {e}")
        return None

def poll_status(job_id: str):
    """Poll backend until job completes."""
    status = "pending"
    with st.spinner("Agents are researching..."):
        while status in ["pending", "running"]:
            try:
                response = requests.get(f"{API_URL}/analyze/{job_id}")
                response.raise_for_status()
                data = response.json()
                status = data.get("status")
                
                if status == "completed":
                    return data
                elif status == "failed":
                    st.error(f"Analysis failed: {data.get('error')}")
                    return None
                    
                time.sleep(2)
            except Exception as e:
                st.error(f"Error checking status: {e}")
                return None
    return None

def fetch_evidence(job_id: str):
    """Fetch the 'Ask Why?' evidence trail."""
    try:
        response = requests.get(f"{API_URL}/analyze/{job_id}/why")
        response.raise_for_status()
        return response.json()
    except Exception as e:
        st.error(f"Failed to fetch evidence: {e}")
        return None

# --- UI Layout ---

st.title("📈 FinGraph")
st.subheader("Multi-Agent Financial Research & Quantitative Intelligence")

# Sidebar
with st.sidebar:
    st.header("New Analysis")
    query = st.text_area("Enter your research request:", 
                         value="Analyze NVDA for the next 6-12 months",
                         height=100)
                         
    if st.button("Run Agents", type="primary", use_container_width=True):
        if query:
            st.session_state.current_job_id = run_analysis(query)
            st.session_state.result_data = None # Clear old results

    st.divider()
    st.caption("""
    **Disclaimer:** This is an AI research tool. 
    Not financial advice. Do your own research.
    """)

# Main Content
if 'current_job_id' in st.session_state and st.session_state.current_job_id:
    job_id = st.session_state.current_job_id
    
    # Only poll if we don't have results yet
    if 'result_data' not in st.session_state or st.session_state.result_data is None:
        result = poll_status(job_id)
        if result:
            st.session_state.result_data = result
            
    if 'result_data' in st.session_state and st.session_state.result_data:
        data = st.session_state.result_data
        
        # Top-level decision banner
        decision = data.get("decision", "neutral").lower()
        color_class = "bullish" if decision == "bullish" else "bearish" if decision == "bearish" else "neutral"
        conf = data.get("confidence_score", 0)
        
        st.markdown(f"""
        <div class="report-card" style="border-left-color: {'#00E676' if decision=='bullish' else '#FF1744' if decision=='bearish' else '#FFC400'};">
            <h2>Overall Assessment: <span class="{color_class}">{decision.upper()}</span></h2>
            <p>Confidence Score: {conf:.1f}%</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Tabs for detailed views
        t_report, t_market, t_tech, t_risk, t_why = st.tabs([
            "📝 Final Report", "📊 Market Overview", "📈 Technical Analysis", "⚠️ Risk Profile", "🕵️‍♂️ Ask Why?"
        ])
        
        with t_report:
            st.markdown(data.get("report", "Report generation failed."))
            
        with t_market:
            m_data = data.get("market_data", {})
            st.subheader(f"{m_data.get('company_name', 'Company')} ({m_data.get('ticker', '')})")
            
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Current Price", f"${m_data.get('current_price', 0):.2f}", f"{m_data.get('price_change_pct', 0):.2f}%")
            col2.metric("Market Cap", f"${m_data.get('market_cap', 0)/1e9:.2f}B")
            col3.metric("P/E Ratio", f"{m_data.get('pe_ratio', 0):.2f}")
            col4.metric("YTD Return", f"{(m_data.get('return_ytd', 0) or 0)*100:.2f}%")
            
            # Note: In a real app, we would fetch historical data here again for plotting,
            # or include the dataframe in the API response (which can be large).
            # For UI mockup purposes, we can just display the metrics.
            st.info("Market charts would render here based on historical OHLCV data.")
            
        with t_tech:
            t_data = data.get("technical_indicators", {})
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Trend", t_data.get('trend_direction', 'N/A').upper())
            col2.metric("RSI (14)", f"{t_data.get('rsi', 0):.1f}", t_data.get('momentum_signal', ''))
            col3.metric("Volatility Regime", t_data.get('volatility_regime', 'N/A').upper())
            
            st.subheader("Key Technical Signals")
            for sig in t_data.get('signals', []):
                st.write(f"- **{sig['indicator']} ({sig['signal'].upper()}):** {sig['description']}")
                
        with t_risk:
            r_data = data.get("risk_metrics", {})
            
            st.subheader(f"Overall Risk Level: {r_data.get('risk_level', '').upper()}")
            st.write(r_data.get('risk_summary', ''))
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Annual Volatility", f"{(r_data.get('annualized_volatility', 0) or 0)*100:.1f}%")
            col2.metric("Max Drawdown", f"{(r_data.get('max_drawdown', 0) or 0)*100:.1f}%")
            col3.metric("Sharpe Ratio", f"{r_data.get('sharpe_ratio', 0):.2f}")
            
        with t_why:
            st.markdown("### The Evidence Trail")
            st.markdown("How the agents reached their conclusion:")
            
            evidence_data = fetch_evidence(job_id)
            if evidence_data:
                for item in evidence_data.get("evidence", []):
                    icon = "✅" if item.get("supports") else "❌"
                    with st.expander(f"{icon} {item.get('claim')} (Conf: {item.get('confidence', 0):.2f})"):
                        st.write(f"**Type:** {item.get('evidence_type').title()}")
                        st.write(f"**Data Point:** {item.get('data_point')}")
else:
    st.info("👈 Enter a query in the sidebar to begin analysis.")
