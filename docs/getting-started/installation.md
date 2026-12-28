# Installation

`posttune-audit` requires **Python 3.10 – 3.12**.

The core package is intentionally lightweight and pure-CPU (NumPy, Pydantic v2, Safetensors, JSON Schema, Typer, Rich) so you can inspect suites, verify snapshots, and diff stages anywhere — including CI runners without GPUs.

## Core Install (Pure CPU)

```bash
pip install -e .
```

This enables:

- The full Python snapshot & divergence API (`load_suite`, `pack_adaptive_top_k`, `save_snapshot`, `load_snapshot`, `compare_live`, `compare_snapshots`).
- The CLI commands `posttune-audit demo`, `posttune-audit check-template`, `posttune-audit suite-info`, `posttune-audit inspect`, and `posttune-audit diff`.

## Optional Runtime Extras

Install only the model backends you need:

| Extra | Purpose | Platforms | Command |
| :--- | :--- | :--- | :--- |
| `[hf]` | Score Hugging Face `transformers` checkpoints (`HFAdapter`) | Linux, macOS, Windows (`bitsandbytes` Linux-only) | `pip install -e ".[hf]"` |
| `[llamacpp]` | Score GGUF checkpoints via `llama-cpp-python >= 0.3.38` (`LlamaCppAdapter`) | Linux, macOS (Metal), Windows | `pip install -e ".[llamacpp]"` |
| `[mlx]` | Apple Silicon `mlx-lm` support *(adapter planned)* | macOS `arm64` only | `pip install -e ".[mlx]"` |
| `[dev]` | Linting (`ruff`), strict typing (`mypy`), tests (`pytest`), docs (`mkdocs-material`) | All | `pip install -e ".[dev]"` |

You can combine extras freely, for example:

```bash
pip install -e ".[hf,llamacpp,dev]"
```

## Verify Your Installation

```bash
posttune-audit --version
posttune-audit suite-info
```
