# llama.cpp Embedding Extraction

> Extract dense vector embeddings from text using GGUF models via llama.cpp for semantic search, RAG, and similarity tasks.

## Overview

### What is this?

This workflow extracts numerical vector representations (embeddings) from text using GGUF-format language models. These vectors capture the semantic meaning of text, enabling machines to understand and compare the meaning of different passages. The workflow wraps the embedding pipeline from [llama.cpp](https://github.com/ggml-org/llama.cpp) in a Python interface.

### Why use this?

Converting text to embeddings is a foundational step in many AI applications. Without a tool like this, you would need to manually manage model loading, tokenization, batching, pooling, and vector normalization -- or rely on remote API calls. This workflow handles the full pipeline locally, keeping your data private and avoiding per-request costs.

### When to use this?

Use this workflow when you need to convert text into fixed-dimensional vectors for downstream tasks.

**Example use cases:**
- Building a retrieval-augmented generation (RAG) pipeline that needs document embeddings
- Computing semantic similarity between sentences or paragraphs
- Clustering documents by topic using vector representations
- Creating a local semantic search index over your own data
- Reranking search results using embedding-based similarity scores

---

## Quick Start

### Prerequisites

- Python 3.10+
- A GGUF embedding model (e.g., [nomic-embed-text](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF), [bge-small](https://huggingface.co/second-state/BGE-Small-EN-v1.5-GGUF), or any GGUF model that supports embedding extraction)
- (Optional) CUDA-capable GPU for faster inference

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-ggml-org-llama-cpp-embedding-extraction.git
cd workflow-ggml-org-llama-cpp-embedding-extraction
pip install -r requirements.txt
```

> **Note:** If you have a CUDA GPU and want GPU acceleration, install with:
> ```bash
> CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python --force-reinstall --no-cache-dir
> ```

### Download a Model

```bash
mkdir -p models
# Example: download nomic-embed-text Q4_K_M quantization
huggingface-cli download nomic-ai/nomic-embed-text-v1.5-GGUF nomic-embed-text-v1.5.Q4_K_M.gguf --local-dir models/
```

### Basic Usage

```bash
# Extract embeddings from a single text
python scripts/extract_embeddings.py -m models/nomic-embed-text-v1.5.Q4_K_M.gguf \
    -p "The quick brown fox jumps over the lazy dog"

# Extract embeddings from multiple texts
python scripts/extract_embeddings.py -m models/nomic-embed-text-v1.5.Q4_K_M.gguf \
    -p "Machine learning is fascinating\nDeep learning uses neural networks"

# Compute similarity between texts
python scripts/compute_similarity.py -m models/nomic-embed-text-v1.5.Q4_K_M.gguf \
    -p "The cat sat on the mat" "The dog lay on the rug" "Quantum physics is complex"
```

---

## Project Structure

```
workflow-ggml-org-llama-cpp-embedding-extraction/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml           # Default configuration (model, context, output settings)
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── loader.py          # GGUF model loading with embedding mode enabled
│   ├── embeddings/
│   │   ├── __init__.py
│   │   └── extractor.py       # Core embedding extraction and batch processing
│   └── utils/
│       ├── __init__.py
│       ├── normalize.py        # Vector normalization and cosine similarity
│       └── output.py           # Output formatting (JSON, raw, console)
├── scripts/
│   ├── extract_embeddings.py   # Main entry point for embedding extraction
│   └── compute_similarity.py   # Pairwise similarity computation tool
└── tests/
    ├── __init__.py
    └── test_normalize.py       # Unit tests for normalization and similarity
```

**Why this structure?** This is an inference/extraction workflow, so the code is organized by responsibility: `models/` handles GGUF loading, `embeddings/` handles the core extraction pipeline, and `utils/` provides shared math and formatting. The `scripts/` directory contains CLI entry points that compose these components. This separation makes it straightforward to use the extraction logic programmatically (via `src/`) or from the command line (via `scripts/`).

---

## Configuration

Configuration can be provided via a YAML file, command-line arguments, or both. CLI arguments always override YAML values.

```bash
# Use the default config file
python scripts/extract_embeddings.py --config config/default.yaml -p "Hello world"

# Override specific settings
python scripts/extract_embeddings.py --config config/default.yaml \
    -m models/bge-small-en.gguf --pooling cls --output-format raw
```

### Key Parameters

| Parameter | CLI Flag | Description | Default |
|-----------|----------|-------------|---------|
| Model path | `-m` / `--model` | Path to the GGUF embedding model | (required) |
| Context size | `--n-ctx` | Maximum tokens per input text | `512` |
| Batch size | `--n-batch` | Max tokens processed per decode call | `512` |
| GPU layers | `--n-gpu-layers` | Layers offloaded to GPU (-1 = all) | `-1` |
| CPU threads | `--n-threads` | Number of CPU threads | `4` |
| Pooling | `--pooling` | Pooling strategy: mean, cls, last, none, rank | `mean` |
| Normalization | `--embd-normalize` | Norm type: -1=none, 0=max-abs, 2=L2 | `2` |
| Output format | `--output-format` | json, json+, array, raw, console | `json` |
| Input prompt | `-p` / `--prompt` | Inline text input (\\n for multi) | - |
| Input file | `-f` / `--file` | Read prompts from text file | - |
| Output file | `-o` / `--output` | Write results to file | stdout |

### Pooling Strategies

| Strategy | Description | When to Use |
|----------|-------------|-------------|
| `mean` | Average all token embeddings | General-purpose (most common) |
| `cls` | Use [CLS] / first token embedding | BERT-style models |
| `last` | Use last token embedding | GPT-style / causal models |
| `none` | Return per-token embeddings (no pooling) | Token-level analysis |
| `rank` | Produce scalar scores for reranking | Cross-encoder reranking |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows 5 steps, matching the [llama.cpp embedding example](https://github.com/ggml-org/llama.cpp/tree/master/examples/embedding):

1. **Load Embedding Model** -- Load a GGUF model with `embeddings=true`, configuring the pooling type
2. **Prepare Input Texts** -- Split input by separator into individual prompts
3. **Tokenize and Batch** -- Convert text to tokens and organize into efficient batches
4. **Compute Embeddings** -- Run the model's decode pass and extract pooled vectors
5. **Normalize and Output** -- Apply L2 normalization and format for output

### Output Formats

**JSON (OpenAI-compatible):**
```json
{
  "object": "list",
  "data": [
    {"object": "embedding", "index": 0, "embedding": [0.012, -0.034, ...]}
  ]
}
```

**JSON+ (with similarity matrix):**
```json
{
  "object": "list",
  "data": [...],
  "cosineSimilarity": [[1.0, 0.87], [0.87, 1.0]]
}
```

**Raw (pipe-friendly):**
```
0.0123456 -0.0345678 0.0567890 ...
0.0234567 -0.0456789 0.0678901 ...
```

### Programmatic Usage

```python
from src.models.loader import ModelConfig, ModelLoader
from src.embeddings.extractor import EmbeddingExtractor, ExtractionConfig
from src.utils.normalize import cosine_similarity

# Load model
config = ModelConfig(model_path="models/nomic-embed-text-v1.5.Q4_K_M.gguf")
model = ModelLoader(config).load()

# Extract embeddings
extractor = EmbeddingExtractor(model, ExtractionConfig(embd_normalize=2))
embeddings = extractor.extract(["Hello world", "Hi there"])

# Compare
sim = cosine_similarity(embeddings[0], embeddings[1])
print(f"Similarity: {sim:.4f}")
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The project uses standard Python type hints and follows PEP 8 conventions. Source files include docstrings referencing the corresponding C++ implementation locations in the llama.cpp repository.

---

## References

- [llama.cpp](https://github.com/ggml-org/llama.cpp) -- The C/C++ inference engine this workflow wraps
- [llama.cpp embedding example](https://github.com/ggml-org/llama.cpp/tree/master/examples/embedding) -- The reference C++ implementation (411 lines)
- [llama-cpp-python](https://github.com/abetlen/llama-cpp-python) -- Python bindings for llama.cpp
- [nomic-embed-text GGUF](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF) -- Example embedding model in GGUF format

---

## License

MIT
