# posttune-audit

**Pinpoint which post-training stage broke your LLM — from ~42 KB portable snapshots.**

`posttune-audit` is a cross-runtime regression auditor for open-weight LLM post-training pipelines. Instead of only telling you whether a final quantized model got worse, it captures compact, SHA-256-verified teacher-forced log-probability snapshots at each stage of your pipeline:

```text
Stage 0 (Base Model)
   │  Factor 1: Fine-tuning shift & forgetting
   ▼
Stage 1 (LoRA / QLoRA / DoRA Adapter)
   │  Factor 2: Adapter merge distortion
   ▼
Stage 2 (Merged FP16 / BF16 Checkpoint)
   │  Factor 3: Quantization drift  |  Factor 4: Chat-template / EOS mismatch
   ▼
Stage 3 (Quantized Export: GGUF / MLX / Ollama)
```

## Key Capabilities & Status (`0.1.0.dev0`)

| Capability | Status | Where to Find It |
| :--- | :---: | :--- |
| Frozen 64-prompt human-gold suite (`builtin_fast_v1`) | **Available** | `posttune_audit.load_suite` / `posttune-audit suite-info` |
| Compact CSR `safetensors` snapshots (`~42 KB`, SHA-256 verified) | **Available** | `save_snapshot`, `load_snapshot`, `posttune-audit inspect` |
| Exact `float64` bounded `JSD`/`TVD` intervals & `KLD` lower bounds | **Available** | `compare_live`, `compare_snapshots`, `posttune-audit diff` |
| Base Hugging Face (`transformers`) & `llama.cpp` GGUF adapters | **Available** | `HFAdapter`, `LlamaCppAdapter` |
| PEFT / QLoRA / DoRA Stage 1–2 loading & merge auditing | *Planned (`v0.1.0`)* | [Stage Semantics](concepts/stage_semantics.md) |
| Zero-GPU chat-template & BOS/EOS parity gate (`check-template`) | *Planned (`v0.1.0`)* | [Stage Semantics](concepts/stage_semantics.md) |
| Apple `mlx-lm` & Ollama adapters, `bisect` counterfactual | *Planned (`v0.1.0`–`v0.2.0`)* | [Stage Semantics](concepts/stage_semantics.md) |

## Where to Start

- **[Installation](getting-started/installation.md)** — Core CPU install and optional runtime extras (`[hf]`, `[llamacpp]`, `[mlx]`).
- **[Quickstart](getting-started/quickstart.md)** — Copy-pasteable pure-CPU Python example, Hugging Face vs. GGUF cross-runtime audit, and CLI walkthrough.
- **[Methodology](concepts/methodology.md)** — How adaptive top-`k` CSR snapshots and exact two-sided divergence bounds work.
- **[Research & Gate-0 Results](research/parity_results.md)** — Empirical validation on `Qwen/Qwen2.5-7B-Instruct` (`100%` containment across `1,374` positions, `~42 KB` vs. `853 MB` `.kld`).
