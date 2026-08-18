"""
Document Ingestion Pipeline
"""

import logging
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from app.rag.vectorstore import add_documents_to_store

logger = logging.getLogger(__name__)

def chunk_text(text: str, metadata: dict = None) -> list[Document]:
    """Split text into chunks with overlap."""
    if not text:
        return []
        
    # We use a larger chunk size for financial documents to keep context
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=300,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    
    # Optional metadata
    meta = metadata or {}
    
    documents = text_splitter.create_documents([text], metadatas=[meta])
    return documents

def process_and_ingest_filing(ticker: str, text: str, source: str, date: str):
    """Chunk a filing and ingest into ChromaDB."""
    logger.info(f"Ingesting filing {source} for {ticker}")
    
    metadata = {
        "ticker": ticker.upper(),
        "source": source,
        "date": date
    }
    
    documents = chunk_text(text, metadata)
    
    if documents:
        # We use the ticker as the collection name
        add_documents_to_store(collection_name=ticker.upper(), documents=documents)
        return len(documents)
    return 0
