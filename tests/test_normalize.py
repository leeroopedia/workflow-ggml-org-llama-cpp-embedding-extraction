"""Tests for embedding normalization and similarity utilities."""

import math

import numpy as np
import pytest

from src.utils.normalize import (
    cosine_similarity,
    normalize_embedding,
    similarity_matrix,
)


class TestNormalizeEmbedding:
    """Tests for normalize_embedding(), ported from common_embd_normalize logic."""

    def test_l2_normalize(self):
        """L2 normalization should produce a unit vector."""
        vec = np.array([3.0, 4.0], dtype=np.float32)
        result = normalize_embedding(vec, embd_norm=2)
        assert result.dtype == np.float32
        np.testing.assert_allclose(result, [0.6, 0.8], atol=1e-6)
        # Verify unit length
        assert abs(np.linalg.norm(result) - 1.0) < 1e-6

    def test_no_normalization(self):
        """embd_norm=-1 should return the input unchanged."""
        vec = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        result = normalize_embedding(vec, embd_norm=-1)
        np.testing.assert_array_equal(result, vec)

    def test_max_abs_normalization(self):
        """embd_norm=0 should scale by max-abs / 32760."""
        vec = np.array([32760.0, 0.0], dtype=np.float32)
        result = normalize_embedding(vec, embd_norm=0)
        np.testing.assert_allclose(result, [1.0, 0.0], atol=1e-5)

    def test_zero_vector(self):
        """Zero vector should remain zero after normalization."""
        vec = np.zeros(4, dtype=np.float32)
        result = normalize_embedding(vec, embd_norm=2)
        np.testing.assert_array_equal(result, np.zeros(4, dtype=np.float32))

    def test_p_norm(self):
        """General p-norm (p=3) normalization."""
        vec = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        result = normalize_embedding(vec, embd_norm=3)
        # p-norm divisor = (1^3 + 2^3 + 3^3)^(1/3) = (1+8+27)^(1/3) = 36^(1/3)
        divisor = 36.0 ** (1.0 / 3.0)
        expected = vec / divisor
        np.testing.assert_allclose(result, expected, atol=1e-5)


class TestCosineSimilarity:
    """Tests for cosine_similarity(), ported from common_embd_similarity_cos logic."""

    def test_identical_vectors(self):
        """Identical vectors should have similarity 1.0."""
        vec = np.array([1.0, 2.0, 3.0])
        assert abs(cosine_similarity(vec, vec) - 1.0) < 1e-6

    def test_orthogonal_vectors(self):
        """Orthogonal vectors should have similarity 0.0."""
        v1 = np.array([1.0, 0.0])
        v2 = np.array([0.0, 1.0])
        assert abs(cosine_similarity(v1, v2)) < 1e-6

    def test_opposite_vectors(self):
        """Opposite vectors should have similarity -1.0."""
        v1 = np.array([1.0, 0.0])
        v2 = np.array([-1.0, 0.0])
        assert abs(cosine_similarity(v1, v2) - (-1.0)) < 1e-6

    def test_both_zero_vectors(self):
        """Two zero vectors should return 1.0 (as in the C++ reference)."""
        zero = np.zeros(3)
        assert cosine_similarity(zero, zero) == 1.0

    def test_one_zero_vector(self):
        """One zero vector and one non-zero should return 0.0."""
        zero = np.zeros(3)
        nonzero = np.array([1.0, 2.0, 3.0])
        assert cosine_similarity(zero, nonzero) == 0.0


class TestSimilarityMatrix:
    """Tests for the pairwise similarity matrix computation."""

    def test_identity_diagonal(self):
        """Diagonal of similarity matrix should be 1.0."""
        vecs = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32)
        mat = similarity_matrix(vecs)
        for i in range(3):
            assert abs(mat[i, i] - 1.0) < 1e-5

    def test_symmetric(self):
        """Similarity matrix should be symmetric."""
        vecs = np.random.randn(4, 8).astype(np.float32)
        mat = similarity_matrix(vecs)
        np.testing.assert_allclose(mat, mat.T, atol=1e-6)

    def test_shape(self):
        """Output shape should be (n, n)."""
        vecs = np.random.randn(5, 10).astype(np.float32)
        mat = similarity_matrix(vecs)
        assert mat.shape == (5, 5)
