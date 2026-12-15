# Stage 0–3 Load, Adapter, Merge, and Export Semantics (`stage_semantics.md`)

**Status:** Frozen Gate-0 Specification (v1.0)  
**Applies to:** Snapshot Schema v1 (`schema_version = 1`)

---

## 1. Purpose

Sequential stage attribution is reproducible only when every stage's weight representation, dequantization behavior, merge procedure, and tokenization boundary are pinned explicitly. This document defines the authoritative load and execution semantics for **Stages 0–3**, **Factor 4 (Template Parity)**, **Factor 5 (Replicate Spread)**, and the **`bisect` Merge × Quant Counterfactual**.

---

## 2. Canonical Pipeline Stages

### Stage 0 — Base Model (`stage = "base"`)
- **Runtime:** Hugging Face `transformers` (`AutoModelForCausalLM.from_pretrained(..., revision=base_revision_sha)`).
- **Precision:** Native checkpoint half-precision (`bfloat16` when the checkpoint's `config.json` specifies `torch_dtype: "bfloat16"` and hardware supports native BF16; otherwise `float16`). Explicitly recorded in `SnapshotManifest.dtype`.
- **Execution:** `model.eval()` under `torch.inference_mode()` with `use_cache=False`, scoring identical pre-tokenized `prompt_ids + canonical_target_ids` (including assistant turn-end / EOS token).
- **Revision Pin:** `base_revision_sha` is mandatory (minimum 7 hex characters; full 40-char commit SHA preferred). Any mismatch against a Hub or cached reference raises Exit Code `3`.

### Stage 1 — Adapter in Training Configuration (`stage = "adapter"`)
Stage 1 isolates **Factor 1 (Fine-Tuning Shift & Forgetting)** in the *exact* numerical representation used during training:

1. **QLoRA (4-bit NF4 Training Config — Linux CUDA):**
   - Loaded via `transformers.BitsAndBytesConfig` pinned to the adapter's training configuration:
     - `load_in_4bit = True`
     - `bnb_4bit_quant_type = "nf4"` (or `"fp4"` if explicitly recorded in `adapter_config.json` / training metadata)
     - `bnb_4bit_use_double_quant = True` (default unless disabled in training config)
     - `bnb_4bit_compute_dtype = torch.bfloat16` (or `torch.float16` matching training precision)
   - Adapter attached via `peft.PeftModel.from_pretrained(base_4bit, adapter_path)` without merging (`merge_method = None`).
   - Exact versions of `bitsandbytes`, `peft`, `transformers`, and `torch` are recorded in `SnapshotManifest.runtime_versions`.
2. **Standard LoRA / DoRA (Full Half-Precision Training Config):**
   - Loaded onto Stage 0 FP16/BF16 base checkpoint via `peft.PeftModel.from_pretrained(base_fp16, adapter_path)` without merging (`merge_method = None`).
3. **Split Factor 1 Reporting:**
   - **Factor 1a:** Distributional shift (`JSD` interval, `TVD` interval, `KLD` lower bound) from Stage 0 → Stage 1 on the diagnostic suite.
   - **Factor 1b:** Task probe accuracy deltas (domain suite gain vs. general-skill retention), reported separately without fusing into a single composite score.

### Stage 2 — Merged Full-Precision Checkpoint (`stage = "merged"`)
Stage 2 isolates **Factor 2 (Adapter Merge Distortion)** — specifically the discrepancy between training-time on-the-fly NF4/adapter forward passes (Stage 1) and the materialized merged FP16/BF16 weights (Stage 2). Every Stage 2 snapshot MUST record `SnapshotManifest.merge_method` from the closed enum:

| `merge_method` | Exact Semantics | Typical Failure Mode Isolated |
| :--- | :--- | :--- |
| `naive` | Direct `peft_model.merge_and_unload()` applied to a 4-bit quantized base model or unadjusted precision path, or adding adapter deltas directly onto base weights without matching training quantization noise. | QLoRA quantization-mismatch bias when NF4 rounding residuals differ from FP16 base weights. |
| `dequant_aware` | Explicit dequantization of the exact 4-bit NF4 base weights to FP16/BF16 (`dequantize_4bit` / Unsloth `save_pretrained_merged(..., save_method="merged_16bit")`) prior to applying `W_merged = W_dequant + (alpha / r) * B @ A`. | Residual drift from dequantization rounding vs. live fused NF4 matmul kernels. |
| `loftq` | LoftQ-initialized adapter merged onto the corresponding quantized-aware base representation using `peft` LoftQ merge semantics. | Initialization/merge mismatch when LoftQ adapters are merged onto raw non-LoftQ base weights. |
| `dora_to_lora` | Conversion of Weight-Decomposed Low-Rank Adaptation (`use_dora=True`, magnitude vector $m$) into merged FP16/BF16 weights (or into an approximate LoRA representation for runtimes lacking native DoRA support). | Magnitude-vector omission or approximation error during DoRA export. |

### Stage 3 — Quantized Export (`stage = "quant"`)
Stage 3 is strictly decomposed into two orthogonal factors so weight-compression error is never conflated with chat-template bugs:

- **Factor 3 — Pure Post-Training Quantization (PTQ) Drift:**
  - Feeds **raw pre-tokenized `input_ids`** (`prompt_ids + canonical_target_ids`) produced by the Stage 0 tokenizer directly into the quantized runtime (`llama.cpp` GGUF via `llama-cpp-python >= 0.3.38` with `logits_all=True`, or Apple `mlx-lm`), bypassing runtime string templates entirely.
  - Measures pure weight/activation quantization error (`Stage 2 → Stage 3`, or `Stage 0 → Stage 3` in 2-stage screening mode).
- **Factor 4 — Deterministic Template & Special-Token Parity Gate:**
  - Compares rendered token IDs, `BOS`/`EOS`/stop token IDs, `add_bos_token`, and control-token boundaries between Hugging Face `tokenizer.apply_chat_template()` and the target serving stack's template (`GGUF` `tokenizer.chat_template` KV header / `minja`, or Ollama Go `text/template`).
  - Runs at zero GPU cost via static inspection (Layer 1) plus optional native runtime rendering (Layer 2).

---

## 3. Merge × Quantization Counterfactual (`bisect` Mode)

Sequential differencing (`0 → 1 → 2 → 3`) is inherently path-dependent because merge distortion and PTQ rounding can interact non-additively. When both artifact paths are available for a standard LoRA (or `dora_to_lora`-converted) adapter, `posttune-audit bisect` computes the explicit counterfactual contrast:

- **Path A (Standard Merged Export):** `Stage 2 (Merged FP16/BF16)` $\rightarrow$ `Quantized Merged GGUF (e.g., Q4_K_M)`.
- **Path B (Unmerged Runtime Adapter Counterfactual):** `Quantized Base GGUF (same quant level)` + `llama.cpp --lora <adapter.gguf>` applied at inference time.
- **Interaction Diagnostic:** Reports the bounded `JSD` / `TVD` / `KLD_lower` divergence between Path A and Path B alongside the sequential deltas, explicitly labeling path-dependence whenever interaction divergence exceeds Factor 5 replicate spread.

---

## 4. Factor 5 — Replicate Hardware & Kernel Spread

Numerical differences across GPU/Metal/CPU kernels, cuBLAS/MPS non-determinism, and batch padding can produce non-zero `JSD` even for identical weights.

- **Protocol:** Execute $R \ge 5$ identical teacher-forced scoring runs for each `(runtime, dtype, device_class, batch_config)` tuple over the built-in suite.
- **Reporting Rule:** Compute pairwise `JSD` and `TVD` across replicates to establish the empirical replicate floor (`median` and `max` replicate JSD). Reports **always** display Factor 5 alongside measured stage drift using explicit comparative labels (`within replicate spread` vs. `exceeds replicate spread`) and **never** subtract a fixed heuristic constant from measured divergence.

---

## 5. Hard Comparability Preconditions (Exit Code `3`)

Comparing any two snapshots $A$ and $B$ MUST fail immediately with Exit Code `3` if:
1. `A.tokenizer_hash != B.tokenizer_hash`
2. `A.suite_hash != B.suite_hash`
3. `A.base_revision_sha != B.base_revision_sha` (for Hub Contract A comparisons against a pinned base snapshot)
4. `artifact_sha256` fails verification against the `.safetensors` payload on disk.
