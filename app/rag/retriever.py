"""
RAG Retriever
"""

import logging
from typing import List

from app.models.schemas import ResearchDocument
from app.rag.vectorstore import get_vectorstore

logger = logging.getLogger(__name__)

def retrieve_relevant_context(query: str, ticker: str, k: int = 5) -> List[ResearchDocument]:
    """Search the vector store for relevant chunks."""
    try:
        vectorstore = get_vectorstore(collection_name=ticker.upper())
        
        # We use similarity search with scores to get relevance
        docs_and_scores = vectorstore.similarity_search_with_score(query, k=k)
        
        results = []
        for doc, score in docs_and_scores:
            meta = doc.metadata
            results.append(ResearchDocument(
                source=meta.get("source", "Unknown Filing"),
                title=f"Excerpt from {meta.get('source', 'Unknown')} ({meta.get('date', 'Unknown Date')})",
                content=doc.page_content,
                relevance_score=float(score), # Lower distance = higher relevance usually
                filing_date=meta.get("date", "")
            ))
            
        return results
        
    except Exception as e:
         logger.warning(f"RAG retrieval failed (possibly no collection exists): {e}")
         return []

def format_context_for_llm(documents: List[ResearchDocument]) -> str:
    """Format retrieved documents into a clean string for the LLM prompt."""
    if not documents:
        return "No relevant financial documents found."
        
    context = []
    for i, doc in enumerate(documents, 1):
        context.append(f"--- Document {i} [{doc.source}] ---")
        context.append(doc.content.strip())
        context.append("")
        
    return "\n".join(context)
