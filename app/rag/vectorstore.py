"""
ChromaDB Vector Store Management
"""

import os
import logging
from typing import List
from langchain_chroma import Chroma
from langchain_core.documents import Document

from app.config import get_settings
from app.rag.embeddings import get_embedding_model

logger = logging.getLogger(__name__)

def get_vectorstore(collection_name: str) -> Chroma:
    """Get or create a Chroma vector store collection."""
    settings = get_settings()
    persist_directory = str(settings.chroma_dir)
    
    return Chroma(
        collection_name=collection_name,
        embedding_function=get_embedding_model(),
        persist_directory=persist_directory
    )

def add_documents_to_store(collection_name: str, documents: List[Document]):
    """Add chunked documents to the vector store."""
    if not documents:
        return
        
    try:
        vectorstore = get_vectorstore(collection_name)
        vectorstore.add_documents(documents)
        logger.info(f"Added {len(documents)} chunks to {collection_name}")
    except Exception as e:
        logger.error(f"Error adding documents to Chroma: {e}")

def delete_collection(collection_name: str):
    """Delete a collection if it exists."""
    try:
        vectorstore = get_vectorstore(collection_name)
        vectorstore.delete_collection()
        logger.info(f"Deleted collection: {collection_name}")
    except Exception as e:
        logger.error(f"Error deleting collection: {e}")
