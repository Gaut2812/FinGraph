"""
Financial Data Tools

Integrates with SEC EDGAR using edgartools to fetch 10-K and 10-Q filings.
"""

import os
import logging
from edgar import set_identity, Company
from app.config import get_settings

logger = logging.getLogger(__name__)

def setup_edgar():
    """Configure SEC EDGAR identity."""
    settings = get_settings()
    if settings.sec_user_agent:
        set_identity(settings.sec_user_agent)
    else:
        logger.warning("SEC_USER_AGENT not set in config! SEC requests may fail.")
        set_identity("FinGraph research@example.com")

def get_company_filings(ticker: str, form_type: str = "10-K", limit: int = 3):
    """
    Get recent filings for a company.
    form_type: "10-K" or "10-Q"
    """
    try:
        setup_edgar()
        company = Company(ticker)
        
        # Get filings
        filings = company.get_filings(form=form_type)
        if not filings:
            return []
            
        # Get the most recent ones
        recent_filings = filings[:limit]
        return recent_filings
    except Exception as e:
        logger.error(f"Error fetching {form_type} for {ticker}: {e}")
        return []

def download_and_extract_filing_text(filing) -> str:
    """Download a filing and extract its clean text."""
    try:
        # edgartools can extract text directly from the filing object
        text = filing.text()
        if not text:
             # Fallback to HTML if text is empty (rare but possible)
             html = filing.html()
             if html:
                  # Very basic strip (in a real scenario, use beautifulsoup)
                  import re
                  text = re.sub('<[^<]+>', ' ', html)
        return text or ""
    except Exception as e:
        logger.error(f"Error extracting text from filing: {e}")
        return ""
