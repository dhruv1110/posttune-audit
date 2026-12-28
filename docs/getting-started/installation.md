# Installation

Use Python 3.10–3.12 in a fresh environment. The core package can check files and compare saved predictions without a GPU or model runtime.

## Install from a checkout

```bash
python -m pip install .
posttune-audit demo
```

Once the preview is available on PyPI, install it with `python -m pip install posttune-audit==0.1.0a1`. Try `posttune-audit check-template --example` to check the public Qwen example online.

## Optional extras

Choose the tools you need when installing from the repository.

| Extra | Purpose | Platforms | Command |
| :--- | :--- | :--- | :--- |
| `[hf]` | Score Hugging Face `transformers` checkpoints (`HFAdapter`) | Linux, macOS, Windows | `pip install -e ".[hf]"` |
| `[llamacpp]` | Score GGUF checkpoints via `llama-cpp-python >= 0.3.38` (`LlamaCppAdapter`) | Linux, macOS (Metal), Windows | `pip install -e ".[llamacpp]"` |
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
