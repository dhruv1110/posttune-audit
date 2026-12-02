# posttune-audit

> **Status:** Early development (`0.1.0.dev0` — Gate-0 estimator parity spike & schema specification).

`posttune-audit` is a cross-runtime diagnostic and regression verification library for open-weight LLM post-training pipelines (`peft` LoRA/QLoRA/DoRA, Unsloth, Axolotl, Hugging Face TRL, `llama.cpp` GGUF, Ollama, and Apple `mlx-lm`).

## Motivation

Post-training workflows frequently pass training-loss checks yet silently degrade after adapter merging and local quantization—losing structured JSON/tool-call validity, dropping reasoning accuracy, or entering generation loops due to chat-template and EOS-token mismatches.

Existing utilities evaluate whether a final model changed, without isolating *which pipeline stage* introduced the regression from compact, portable artifacts:

- **`llama-perplexity --kl-divergence`** (`llama.cpp`) provides full-vocabulary KL reference measurements inside `llama.cpp`, requiring multi-gigabyte `.kld` dumps and operating only on GGUF checkpoints.
- **`lm-evaluation-harness`** measures per-checkpoint benchmark scores without stage-level snapshots or cross-stack template/special-token parity verification.

`posttune-audit` combines:
1. **Compact (`< 20 MB`) CSR-packed `safetensors` stage snapshots** storing teacher-forced `float32` log-probabilities over adaptive top-`k` candidate sets (`>= 99.9%` probability mass) with explicit residual tail-mass tracking.
2. **Stage-wise sequential attribution** across Base (`Stage 0`), Training-Config Adapter (`Stage 1`), Merged Full-Precision (`Stage 2`), and Quantized Export (`Stage 3`), reporting two-sided bounded Jensen-Shannon Divergence (`JSD`) and Total Variation Distance (`TVD`) intervals alongside rigorous `KLD` lower bounds.
3. **Zero-GPU chat-template and special-token parity verification** across Hugging Face `jinja2`, GGUF `minja` KV headers (including remote HTTP `Range` inspection), and Ollama Go templates.

## Repository Layout (Gate-0 Baseline)

- [`docs/protocol.md`](docs/protocol.md) — Pre-registered Gate-0 parity spike protocol, estimator bounds, and Snapshot Schema v1 layout.
- `src/posttune_audit/core/schemas.py` — Snapshot Schema v1 manifest, diagnostic suite JSONL contracts, and CSR log-probability containers.
- `tests/unit/` — Unit tests for schema invariants and CSR offset validation.

## Development Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## License

MIT — see [`LICENSE`](LICENSE).
