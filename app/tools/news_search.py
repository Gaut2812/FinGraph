"""
News Aggregation Tool

Fetches recent news from Yahoo Finance.
"""

import yfinance as yf
import logging

logger = logging.getLogger(__name__)

def get_stock_news(ticker: str, limit: int = 5) -> list:
    """Fetch recent news for a ticker."""
    try:
        stock = yf.Ticker(ticker)
        news = stock.news
        
        results = []
        for item in news[:limit]:
            results.append({
                "title": item.get("title", ""),
                "publisher": item.get("publisher", ""),
                "link": item.get("link", ""),
                "published_at": item.get("providerPublishTime", 0) # UNIX timestamp
            })
            
        return results
    except Exception as e:
        logger.error(f"Error fetching news for {ticker}: {e}")
        return []
