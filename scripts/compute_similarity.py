#!/usr/bin/env python3
"""
Compute cosine similarity between text pairs using embedding extraction.

Loads a GGUF embedding model, extracts embeddings for the provided texts,
and prints a pairwise cosine similarity matrix. Useful for quick semantic
similarity checks without needing to post-process embedding output.

Usage:
    # Compare two texts
    python scripts/compute_similarity.py -m models/nomic-embed.Q4_K_M.gguf \\
        -p "The cat sat on the mat" "The dog lay on the rug"

    # Compare texts from a file
    python scripts/compute_similarity.py -m models/nomic-embed.Q4_K_M.gguf \\
        -f sentences.txt

    # Show all options
    python scripts/compute_similarity.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.loader import ModelConfig, ModelLoader
from src.embeddings.extractor import EmbeddingExtractor, ExtractionConfig
from src.utils.normalize import similarity_matrix

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-m", "--model", type=str, required=True,
        help="Path to GGUF embedding model file",
    )
    parser.add_argument(
        "-p", "--prompts", type=str, nargs="+",
        help="Two or more texts to compare",
    )
    parser.add_argument(
        "-f", "--file", type=str,
        help="Read texts from a file (one per line)",
    )
    parser.add_argument(
        "--n-ctx", type=int, default=512,
        help="Context window size (default: 512)",
    )
    parser.add_argument(
        "--n-gpu-layers", type=int, default=-1,
        help="Layers to offload to GPU, -1 = all (default: -1)",
    )
    parser.add_argument(
        "--pooling", type=str, default="mean",
        choices=["mean", "cls", "last", "none", "rank"],
        help="Pooling strategy (default: mean)",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Enable verbose model output",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Gather texts
    if args.prompts:
        texts = args.prompts
    elif args.file:
        path = Path(args.file)
        if not path.exists():
            logger.error("File not found: %s", path)
            sys.exit(1)
        texts = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    else:
        logger.error("Provide texts with -p or a file with -f")
        sys.exit(1)

    if len(texts) < 2:
        logger.error("Need at least 2 texts to compute similarity")
        sys.exit(1)

    # Load model
    config = ModelConfig(
        model_path=args.model,
        n_ctx=args.n_ctx,
        n_gpu_layers=args.n_gpu_layers,
        pooling_type=args.pooling,
        verbose=args.verbose,
    )
    model = ModelLoader(config).load()

    # Extract embeddings
    extractor = EmbeddingExtractor(model, ExtractionConfig(embd_normalize=2))
    embeddings = extractor.extract(texts)

    # Compute and display similarity matrix
    sim_matrix = similarity_matrix(embeddings)
    n = len(texts)

    print("\nCosine Similarity Matrix:")
    print()

    # Header
    header = "       " + "  ".join(f"[{i:>3d}]" for i in range(n))
    print(header)

    # Rows
    for i in range(n):
        row = f"[{i:>3d}]  " + "  ".join(f"{sim_matrix[i, j]:5.2f}" for j in range(n))
        print(row)

    print()

    # Legend
    print("Texts:")
    for i, text in enumerate(texts):
        truncated = text[:70] + "..." if len(text) > 70 else text
        print(f"  [{i}] {truncated}")

    print()
    logger.info("Similarity computation completed")


if __name__ == "__main__":
    main()
