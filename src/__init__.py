"""
Embedding extraction workflow for llama.cpp GGUF models.

Provides a Python interface for extracting dense vector embeddings from text
using GGUF embedding models via llama-cpp-python.
"""

from src.models.loader import ModelLoader
from src.embeddings.extractor import EmbeddingExtractor
from src.utils.normalize import normalize_embedding, cosine_similarity

__all__ = [
    "ModelLoader",
    "EmbeddingExtractor",
    "normalize_embedding",
    "cosine_similarity",
]
