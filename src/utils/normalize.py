"""
Embedding normalization and similarity utilities.

Direct Python ports of the C++ implementations in common/common.cpp:
  - common_embd_normalize (lines 1541-1575)
  - common_embd_similarity_cos (lines 1577-1596)
"""

import math

import numpy as np


def normalize_embedding(inp: np.ndarray, embd_norm: int = 2) -> np.ndarray:
    """Normalize an embedding vector using the specified norm.

    This is a faithful port of common_embd_normalize() from
    common/common.cpp:1541-1575.

    Args:
        inp: Input embedding vector of shape (n_embd,).
        embd_norm: Normalization mode:
            -1 = no normalization (return as-is)
             0 = max-absolute normalization (scaled to int16 range)
             2 = L2 (euclidean) normalization (default, most common)
             p = general p-norm for any other positive integer

    Returns:
        Normalized embedding vector of the same shape.

    Example:
        >>> vec = np.array([3.0, 4.0])
        >>> normalize_embedding(vec, embd_norm=2)
        array([0.6, 0.8])
    """
    inp = np.asarray(inp, dtype=np.float64)

    if embd_norm == -1:
        # No normalization
        return inp.astype(np.float32)

    if embd_norm == 0:
        # Max-absolute normalization, scaled to int16 range
        max_abs = np.max(np.abs(inp))
        divisor = max_abs / 32760.0
    elif embd_norm == 2:
        # L2 (euclidean) normalization
        divisor = math.sqrt(float(np.sum(inp * inp)))
    else:
        # General p-norm
        divisor = float(np.sum(np.abs(inp) ** embd_norm)) ** (1.0 / embd_norm)

    norm_factor = (1.0 / divisor) if divisor > 0.0 else 0.0
    return (inp * norm_factor).astype(np.float32)


def cosine_similarity(embd1: np.ndarray, embd2: np.ndarray) -> float:
    """Compute cosine similarity between two embedding vectors.

    Port of common_embd_similarity_cos() from common/common.cpp:1577-1596.

    Args:
        embd1: First embedding vector.
        embd2: Second embedding vector.

    Returns:
        Cosine similarity in the range [-1, 1].
        Returns 1.0 if both vectors are zero, 0.0 if only one is zero.

    Example:
        >>> cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 1.0]))
        0.0
        >>> cosine_similarity(np.array([1.0, 0.0]), np.array([1.0, 0.0]))
        1.0
    """
    embd1 = np.asarray(embd1, dtype=np.float64)
    embd2 = np.asarray(embd2, dtype=np.float64)

    dot = float(np.dot(embd1, embd2))
    norm1 = float(np.dot(embd1, embd1))
    norm2 = float(np.dot(embd2, embd2))

    if norm1 == 0.0 or norm2 == 0.0:
        if norm1 == 0.0 and norm2 == 0.0:
            return 1.0
        return 0.0

    return dot / (math.sqrt(norm1) * math.sqrt(norm2))


def similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Compute a pairwise cosine similarity matrix.

    Mirrors the similarity matrix output from embedding.cpp:344-359.

    Args:
        embeddings: Array of shape (n, d) where n is the number of embeddings.

    Returns:
        Similarity matrix of shape (n, n).
    """
    n = embeddings.shape[0]
    matrix = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(n):
            matrix[i, j] = cosine_similarity(embeddings[i], embeddings[j])
    return matrix
