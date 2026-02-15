"""
Embedding extraction from text inputs.

Implements the core embedding pipeline: text preparation, tokenization,
batch decoding, and embedding retrieval. This mirrors the logic in
llama.cpp's examples/embedding/embedding.cpp, adapted to the llama-cpp-python
bindings.
"""

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
from llama_cpp import Llama

from src.utils.normalize import normalize_embedding

logger = logging.getLogger(__name__)


@dataclass
class ExtractionConfig:
    """Configuration for the extraction process.

    Args:
        embd_normalize: Normalization method for output embeddings.
            -1 = none, 0 = max-abs (int16 range), 2 = L2 euclidean (default).
        separator: Separator for splitting multi-text input into individual prompts.
    """

    embd_normalize: int = 2
    separator: str = "\n"


class EmbeddingExtractor:
    """Extract dense vector embeddings from text using a loaded GGUF model.

    This class implements the 5-step embedding extraction workflow:
      1. Model is loaded externally and passed in
      2. Input texts are prepared (split by separator)
      3. Texts are tokenized and batched internally by llama-cpp-python
      4. Embeddings are computed via the model's decode pass
      5. Embeddings are normalized and returned

    The llama-cpp-python library handles tokenization and batching internally,
    so this class focuses on the higher-level orchestration equivalent to the
    C++ reference (examples/embedding/embedding.cpp:240-284).

    Example:
        >>> extractor = EmbeddingExtractor(model, ExtractionConfig())
        >>> embeddings = extractor.extract(["Hello world", "Test input"])
        >>> print(embeddings.shape)  # (2, n_embd)
    """

    def __init__(self, model: Llama, config: Optional[ExtractionConfig] = None) -> None:
        self.model = model
        self.config = config or ExtractionConfig()
        self._n_embd = model.n_embd()

    @property
    def embedding_dim(self) -> int:
        """The dimensionality of the embedding vectors."""
        return self._n_embd

    def prepare_inputs(self, text: str) -> list[str]:
        """Split a text blob into individual prompts.

        Mirrors the split_lines() helper from embedding.cpp:13-27, which
        splits the input by a configurable separator.

        Args:
            text: Raw input text, potentially containing multiple prompts
                  separated by the configured separator.

        Returns:
            A list of individual prompt strings.
        """
        prompts = text.split(self.config.separator)
        # Remove empty strings from trailing separators
        prompts = [p for p in prompts if p.strip()]
        if not prompts:
            raise ValueError("No non-empty prompts found in input text")
        logger.info("Prepared %d prompt(s) from input", len(prompts))
        return prompts

    def extract(self, texts: list[str]) -> np.ndarray:
        """Extract embeddings for a list of text inputs.

        This is the main entry point. It sends each text through the model's
        embedding endpoint, then normalizes the resulting vectors.

        The llama-cpp-python `embed()` method internally handles:
          - Tokenization (llama_tokenize)
          - Batch construction (llama_batch_init / common_batch_add)
          - Decode pass (llama_decode)
          - Embedding retrieval (llama_get_embeddings_seq / _ith)

        This mirrors the batch loop in embedding.cpp:262-284.

        Args:
            texts: List of input strings to embed.

        Returns:
            A numpy array of shape (len(texts), n_embd) with normalized embeddings.

        Raises:
            ValueError: If texts is empty.
            RuntimeError: If the model fails to produce embeddings.
        """
        if not texts:
            raise ValueError("Input text list is empty")

        logger.info("Extracting embeddings for %d text(s)", len(texts))

        all_embeddings: list[np.ndarray] = []

        for i, text in enumerate(texts):
            logger.debug("Processing text %d/%d (%d chars)", i + 1, len(texts), len(text))

            # llama-cpp-python's embed() returns a list of embedding vectors.
            # For pooled models, each input produces one vector.
            result = self.model.embed(text)

            if result is None:
                raise RuntimeError(f"Model returned no embedding for text {i}")

            emb = np.array(result, dtype=np.float32)

            # embed() may return shape (n_embd,) for a single input
            if emb.ndim == 1:
                emb = emb.reshape(1, -1)

            all_embeddings.append(emb)

        # Stack all embeddings: shape (n_texts, n_embd)
        raw_embeddings = np.vstack(all_embeddings)

        # Normalize each embedding vector (mirrors common_embd_normalize from
        # common/common.cpp:1541-1575)
        normalized = np.zeros_like(raw_embeddings)
        for i in range(raw_embeddings.shape[0]):
            normalized[i] = normalize_embedding(
                raw_embeddings[i], self.config.embd_normalize
            )

        logger.info(
            "Extracted %d embedding(s) of dimension %d",
            normalized.shape[0],
            normalized.shape[1],
        )

        return normalized

    def extract_from_text(self, text: str) -> np.ndarray:
        """Convenience method: split text by separator, then extract.

        Combines the prepare_inputs() and extract() steps.

        Args:
            text: Raw text blob with prompts separated by the configured separator.

        Returns:
            Normalized embedding array of shape (n_prompts, n_embd).
        """
        prompts = self.prepare_inputs(text)
        return self.extract(prompts)
