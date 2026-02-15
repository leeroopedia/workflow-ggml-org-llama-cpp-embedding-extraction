#!/usr/bin/env python3
"""
Extract dense vector embeddings from text using a GGUF embedding model.

This is the main entry point for the embedding extraction workflow.
It loads a GGUF model, processes input texts, and outputs normalized
embedding vectors in the requested format.

Usage:
    # Extract embeddings from command-line text
    python scripts/extract_embeddings.py -m models/nomic-embed.Q4_K_M.gguf -p "Hello world"

    # Extract embeddings from multiple texts (newline-separated)
    python scripts/extract_embeddings.py -m models/nomic-embed.Q4_K_M.gguf \\
        -p "The cat sat on the mat\\nThe dog lay on the rug"

    # Read prompts from a file and output as JSON
    python scripts/extract_embeddings.py -m models/nomic-embed.Q4_K_M.gguf \\
        -f prompts.txt --output-format json

    # Use a YAML config file
    python scripts/extract_embeddings.py --config config/default.yaml

    # Show all options
    python scripts/extract_embeddings.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import yaml

# Allow running from the repository root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.loader import ModelConfig, ModelLoader
from src.embeddings.extractor import EmbeddingExtractor, ExtractionConfig
from src.utils.output import format_embeddings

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

    # Model arguments
    model_group = parser.add_argument_group("Model")
    model_group.add_argument(
        "-m", "--model",
        type=str,
        help="Path to GGUF embedding model file",
    )
    model_group.add_argument(
        "--n-ctx", type=int, default=None,
        help="Context window size (default: 512)",
    )
    model_group.add_argument(
        "--n-batch", type=int, default=None,
        help="Batch size for token processing (default: 512)",
    )
    model_group.add_argument(
        "--n-gpu-layers", type=int, default=None,
        help="Layers to offload to GPU, -1 = all (default: -1)",
    )
    model_group.add_argument(
        "--n-threads", type=int, default=None,
        help="CPU threads (default: 4)",
    )
    model_group.add_argument(
        "--pooling", type=str, default=None,
        choices=["mean", "cls", "last", "none", "rank"],
        help="Pooling strategy (default: mean)",
    )

    # Input arguments
    input_group = parser.add_argument_group("Input")
    input_group.add_argument(
        "-p", "--prompt",
        type=str,
        help="Input text (use \\n for multiple prompts)",
    )
    input_group.add_argument(
        "-f", "--file",
        type=str,
        help="Read prompts from a text file (one per line)",
    )
    input_group.add_argument(
        "--separator", type=str, default=None,
        help="Separator for splitting multi-prompt input (default: newline)",
    )

    # Output arguments
    output_group = parser.add_argument_group("Output")
    output_group.add_argument(
        "--output-format", type=str, default=None,
        choices=["json", "json+", "array", "raw", "console"],
        help="Output format (default: json)",
    )
    output_group.add_argument(
        "-o", "--output", type=str, default=None,
        help="Write output to file instead of stdout",
    )
    output_group.add_argument(
        "--embd-normalize", type=int, default=None,
        help="Normalization: -1=none, 0=max-abs, 2=L2 (default: 2)",
    )

    # Config file
    parser.add_argument(
        "--config", type=str, default=None,
        help="YAML configuration file (CLI args override config values)",
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Enable verbose model output",
    )

    return parser.parse_args()


def load_config(config_path: str) -> dict:
    """Load a YAML configuration file."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path) as f:
        return yaml.safe_load(f)


def main() -> None:
    args = parse_args()

    # Load base config from YAML if provided
    cfg: dict = {}
    if args.config:
        cfg = load_config(args.config)

    # Build model config, CLI args override YAML values
    model_cfg = cfg.get("model", {})
    ctx_cfg = cfg.get("context", {})
    output_cfg = cfg.get("output", {})
    input_cfg = cfg.get("input", {})

    model_path = args.model or model_cfg.get("path", "models/your-embedding-model.gguf")
    n_ctx = args.n_ctx or ctx_cfg.get("n_ctx", 512)
    n_batch = args.n_batch or ctx_cfg.get("n_batch", 512)
    n_gpu_layers = args.n_gpu_layers if args.n_gpu_layers is not None else model_cfg.get("n_gpu_layers", -1)
    n_threads = args.n_threads or ctx_cfg.get("n_threads", 4)
    pooling = args.pooling or cfg.get("pooling_type", "mean")
    embd_normalize = args.embd_normalize if args.embd_normalize is not None else cfg.get("embd_normalize", 2)
    output_format = args.output_format or output_cfg.get("format", "json")
    separator = args.separator or input_cfg.get("separator", "\n")
    output_file = args.output or output_cfg.get("file")

    model_config = ModelConfig(
        model_path=model_path,
        n_ctx=n_ctx,
        n_batch=n_batch,
        n_gpu_layers=n_gpu_layers,
        n_threads=n_threads,
        pooling_type=pooling,
        use_mmap=model_cfg.get("use_mmap", True),
        verbose=args.verbose,
    )

    # Determine input text
    if args.prompt:
        # Replace literal \n with actual newlines
        text = args.prompt.replace("\\n", "\n")
    elif args.file:
        file_path = Path(args.file)
        if not file_path.exists():
            logger.error("Input file not found: %s", file_path)
            sys.exit(1)
        text = file_path.read_text()
    else:
        # Try reading from stdin if not a TTY
        if not sys.stdin.isatty():
            text = sys.stdin.read()
        else:
            logger.error("No input provided. Use -p, -f, or pipe text via stdin.")
            sys.exit(1)

    # Step 1: Load model
    logger.info("Starting embedding extraction workflow")
    loader = ModelLoader(model_config)
    model = loader.load()

    # Steps 2-5: Extract embeddings
    extraction_config = ExtractionConfig(
        embd_normalize=embd_normalize,
        separator=separator,
    )
    extractor = EmbeddingExtractor(model, extraction_config)
    prompts = extractor.prepare_inputs(text)
    embeddings = extractor.extract(prompts)

    # Format and output
    output_str = format_embeddings(
        embeddings, prompts, output_format=output_format, embd_normalize=embd_normalize
    )

    if output_file:
        Path(output_file).write_text(output_str)
        logger.info("Output written to %s", output_file)
    else:
        print(output_str)

    logger.info("Embedding extraction completed successfully")


if __name__ == "__main__":
    main()
