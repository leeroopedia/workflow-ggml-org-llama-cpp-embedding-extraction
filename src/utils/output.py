"""
Output formatting for embedding results.

Provides multiple output formats matching the C++ reference implementation
in examples/embedding/embedding.cpp:286-401:
  - "json":    OpenAI-compatible JSON with embedding objects
  - "json+":   JSON with embeddings + cosine similarity matrix
  - "array":   Bare JSON array of embedding arrays
  - "raw":     Space-separated floats, one embedding per line
  - "console": Human-readable summary with truncated vectors
"""

import json
import logging
from typing import Optional

import numpy as np

from src.utils.normalize import cosine_similarity

logger = logging.getLogger(__name__)


def format_embeddings(
    embeddings: np.ndarray,
    prompts: list[str],
    output_format: str = "json",
    embd_normalize: int = 2,
) -> str:
    """Format embedding results for output.

    Args:
        embeddings: Array of shape (n, d) with normalized embeddings.
        prompts: The original input prompts (used for console display).
        output_format: One of "json", "json+", "array", "raw", "console".
        embd_normalize: Normalization mode (affects float precision in raw format).

    Returns:
        Formatted string representation of the embeddings.
    """
    n_embd_count = embeddings.shape[0]
    n_embd = embeddings.shape[1]

    if output_format == "json":
        return _format_json(embeddings, n_embd_count, n_embd, embd_normalize)
    elif output_format == "json+":
        return _format_json_plus(embeddings, prompts, n_embd_count, n_embd, embd_normalize)
    elif output_format == "array":
        return _format_array(embeddings, n_embd_count, n_embd, embd_normalize)
    elif output_format == "raw":
        return _format_raw(embeddings, n_embd_count, n_embd, embd_normalize)
    elif output_format == "console":
        return _format_console(embeddings, prompts, n_embd_count, n_embd, embd_normalize)
    else:
        raise ValueError(
            f"Unknown output format '{output_format}'. "
            "Valid options: json, json+, array, raw, console"
        )


def _fmt_float(value: float, embd_normalize: int) -> str:
    """Format a single float value based on normalization mode."""
    if embd_normalize == 0:
        return f"{value:.0f}"
    return f"{value:.7f}"


def _format_json(
    embeddings: np.ndarray,
    n_embd_count: int,
    n_embd: int,
    embd_normalize: int,
) -> str:
    """OpenAI-compatible JSON output (embedding.cpp:363-398)."""
    data = []
    for j in range(n_embd_count):
        data.append({
            "object": "embedding",
            "index": j,
            "embedding": embeddings[j].tolist(),
        })

    result = {
        "object": "list",
        "data": data,
    }
    return json.dumps(result, indent=2)


def _format_json_plus(
    embeddings: np.ndarray,
    prompts: list[str],
    n_embd_count: int,
    n_embd: int,
    embd_normalize: int,
) -> str:
    """JSON output with cosine similarity matrix (embedding.cpp:381-396)."""
    data = []
    for j in range(n_embd_count):
        data.append({
            "object": "embedding",
            "index": j,
            "embedding": embeddings[j].tolist(),
        })

    sim_matrix: list[list[float]] = []
    if n_embd_count > 1:
        for i in range(n_embd_count):
            row = []
            for j in range(n_embd_count):
                sim = cosine_similarity(embeddings[i], embeddings[j])
                row.append(round(sim, 2))
            sim_matrix.append(row)

    result: dict = {
        "object": "list",
        "data": data,
    }
    if sim_matrix:
        result["cosineSimilarity"] = sim_matrix

    return json.dumps(result, indent=2)


def _format_array(
    embeddings: np.ndarray,
    n_embd_count: int,
    n_embd: int,
    embd_normalize: int,
) -> str:
    """Bare JSON array of embedding arrays (embedding.cpp:363-378)."""
    arrays = [embeddings[j].tolist() for j in range(n_embd_count)]
    return json.dumps(arrays)


def _format_raw(
    embeddings: np.ndarray,
    n_embd_count: int,
    n_embd: int,
    embd_normalize: int,
) -> str:
    """Space-separated floats, one embedding per line (embedding.cpp:399-401)."""
    lines = []
    for j in range(n_embd_count):
        parts = [_fmt_float(float(embeddings[j, i]), embd_normalize) for i in range(n_embd)]
        lines.append(" ".join(parts))
    return "\n".join(lines)


def _format_console(
    embeddings: np.ndarray,
    prompts: list[str],
    n_embd_count: int,
    n_embd: int,
    embd_normalize: int,
) -> str:
    """Human-readable console output (embedding.cpp:286-361)."""
    lines = []

    for j in range(n_embd_count):
        # Show first 16 dimensions for multi-prompt, full for single
        show_dims = n_embd if n_embd_count == 1 else min(16, n_embd)
        parts = [_fmt_float(float(embeddings[j, i]), embd_normalize) for i in range(show_dims)]
        suffix = " ..." if show_dims < n_embd else ""
        lines.append(f"embedding {j}: {' '.join(parts)}{suffix}")

    # Cosine similarity matrix for multiple prompts
    if n_embd_count > 1:
        lines.append("")
        lines.append("cosine similarity matrix:")
        lines.append("")

        # Header row with truncated prompt names
        header = "  ".join(f"{p[:6]:>6s}" for p in prompts)
        lines.append(header)

        for i in range(n_embd_count):
            row_parts = []
            for j in range(n_embd_count):
                sim = cosine_similarity(embeddings[i], embeddings[j])
                row_parts.append(f"{sim:6.2f}")
            row_label = prompts[i][:10] if i < len(prompts) else ""
            lines.append("  ".join(row_parts) + f" {row_label}")

    return "\n".join(lines)
