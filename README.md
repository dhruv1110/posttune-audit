# posttune-audit

> **Status:** Gate-0 cleared (`0.1.0.dev0` — parity spike validated on `Qwen/Qwen2.5-7B-Instruct`, Snapshot Schema v1 & `builtin_fast_v1` frozen; entering `v0.1.0` core development).

`posttune-audit` is a cross-runtime diagnostic and regression verification library for open-weight LLM post-training pipelines (`peft` LoRA/QLoRA/DoRA, Unsloth, Axolotl, Hugging Face TRL, `llama.cpp` GGUF, Ollama, and Apple `mlx-lm`).

## Motivation

Post-training workflows frequently pass training-loss checks yet silently degrade after adapter merging and local quantization—losing structured JSON/tool-call validity, dropping reasoning accuracy, or entering generation loops due to chat-template and EOS-token mismatches.

Existing utilities evaluate whether a final model changed, without isolating *which pipeline stage* introduced the regression from compact, portable artifacts:

- **`llama-perplexity --kl-divergence`** (`llama.cpp`) provides full-vocabulary KL reference measurements inside `llama.cpp`, requiring multi-gigabyte `.kld` dumps (`853 MB` even on our 64-prompt suite) and operating only on GGUF checkpoints.
- **`lm-evaluation-harness`** measures per-checkpoint benchmark scores without stage-level snapshots or cross-stack template/special-token parity verification.

`posttune-audit` combines:
1. **Compact (`< 20 MB`, empirically `~43 KB` on `Qwen2.5-7B-Instruct`) CSR-packed `safetensors` stage snapshots** storing teacher-forced `float32` log-probabilities over adaptive top-`k` candidate sets (`>= 99.9%` probability mass, `k_max = 512`) with exact `float64`-summed residual tail-mass tracking.
2. **Stage-wise sequential attribution** across Base (`Stage 0`), Training-Config Adapter (`Stage 1`), Merged Full-Precision (`Stage 2`), and Quantized Export (`Stage 3`), reporting exact two-sided bounded Jensen-Shannon Divergence (`JSD`) and Total Variation Distance (`TVD`) intervals alongside rigorous `KLD` lower bounds (**100.0% empirical containment** across `1,374` positions in Gate-0, Live Mode mean `JSD` width `~8e-5` nats).
3. **Zero-GPU chat-template and special-token parity verification** across Hugging Face `jinja2`, GGUF `minja` KV headers (including remote HTTP `Range` inspection), and Ollama Go templates.

## Repository Layout

- [`docs/protocol.md`](docs/protocol.md) — Gate-0 parity spike protocol and measured empirical summary.
- [`docs/parity_results.md`](docs/parity_results.md) — Full Gate-0 empirical results on `Qwen/Qwen2.5-7B-Instruct` (`FP16`, `Q8_0`, `Q5_K_M`, `Q4_K_M`).
- [`docs/suite_spec.md`](docs/suite_spec.md) — Frozen 64-prompt built-in diagnostic suite (`builtin_fast_v1.jsonl`) specification and `< 20 MB` storage proof.
- [`docs/stage_semantics.md`](docs/stage_semantics.md) — Pinned Stage 0–3 load, adapter, merge, export, and `bisect` counterfactual semantics.
- [`docs/hub_license_audit.md`](docs/hub_license_audit.md) — Base-model license audit separating Contract A Hub models from local-generator models.
- [`docs/studies/`](docs/studies/) — Pre-registrations for Study 1 (injected-fault validation) and Study 2 (stratified community field audit).
- `src/posttune_audit/core/` — Snapshot Schema v1 contracts (`schemas.py`), deterministic hashing & target slicing (`hashing.py`), and CSR `safetensors` I/O (`snapshot.py`).
- `src/posttune_audit/metrics/divergence.py` — Exact `float64` Live Mode and Offline Intersection bounded `JSD`/`TVD`/`KLD_lower` engine.
- `src/posttune_audit/adapters/` — `RuntimeAdapter` protocol (`base.py`), `HFAdapter` (`hf_peft.py`), and chunked `LlamaCppAdapter` (`llamacpp_adapter.py`).
- `scripts/run_parity_spike.py` — Reproducible Gate-0 parity spike runner.
- `tests/unit/` — Unit and contract tests for schema invariants, CSR snapshots, analytical & Monte Carlo divergence bounds, and suite budget validation.

## Development Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## License

MIT — see [`LICENSE`](LICENSE).
