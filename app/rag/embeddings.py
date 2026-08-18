"""
Embedding Model Configuration
"""

from langchain_community.embeddings import HuggingFaceEmbeddings
from app.config import get_settings
import logging

logger = logging.getLogger(__name__)

# Cache the model instance so we don't load it multiple times
_embed_model = None

def get_embedding_model():
    """Get or initialize the embedding model."""
    global _embed_model
    
    if _embed_model is None:
        settings = get_settings()
        logger.info(f"Loading embedding model: {settings.embedding_model}")
        try:
            _embed_model = HuggingFaceEmbeddings(
                model_name=settings.embedding_model,
                model_kwargs={'device': 'cpu'}, # Use CPU by default for portability
                encode_kwargs={'normalize_embeddings': True}
            )
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            raise
            
    return _embed_model
