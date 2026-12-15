# Study 1 Pre-Registration: Injected-Fault Ground-Truth Validation Benchmark

**Status:** Draft Pre-Registration (ready for OSF / Zenodo timestamping prior to data collection)  
**Target Execution Window:** Month 2  
**Repository:** `posttune-audit` (`v0.2.0`)

---

## 1. Research Question & Primary Hypotheses

**Question:** Can stage-attributed, cross-runtime comparison from compact (`< 20 MB`) CSR teacher-forced snapshots paired with a deterministic chat-template parity gate accurately isolate which post-training pipeline stage introduced a behavioral regression—and outperform perplexity-only and end-to-end benchmark baselines in diagnostic attribution?

- **H1 (Attribution Precision & Recall):** Across $\ge 6$ controlled fault classes injected at known pipeline stages, `posttune-audit` achieves stage-attribution precision $\ge 0.85$ and recall $\ge 0.85$ (macro-averaged across fault classes and base model families), attributing each injected regression to its true causal stage/factor (`Factor 1`, `Factor 2`, `Factor 3`, or `Factor 4`).
- **H2 (Improvement Over Existing Baselines):** Perplexity-only checks (`llama-perplexity` on the final GGUF) and end-to-end benchmark evaluation (`lm-evaluation-harness` on Stage 0 vs. Stage 3) detect aggregate quality degradation on severe faults but cannot distinguish Stage 1/2/3/4 root causes (and fail to isolate silent EOS/chat-template regressions until generation loops occur).
- **H3 (Bound Soundness & Compactness):** Across all benchmark snapshots, CSR `.safetensors` artifacts remain strictly `< 20.0 MB` and empirical two-sided `JSD` / `TVD` intervals bracket full-vocabulary divergence on $100\%$ of evaluated positions.

---

## 2. Experimental Design

### 2.1 Base Model Families ($\ge 3$ License-Cleared Models, SHA-Pinned)
1. `Qwen/Qwen2.5-7B-Instruct` (Apache-2.0; ChatML `<|im_start|>`/`<|im_end|>` template, 152k vocab)
2. `mistralai/Mistral-7B-Instruct-v0.3` (Apache-2.0; `[INST]`/`[/INST]` template, 32k vocab)
3. `microsoft/Phi-3.5-mini-instruct` or `HuggingFaceTB/SmolLM2-1.7B-Instruct` (MIT / Apache-2.0; smaller-scale validation across distinct tokenizer/template family)

Exact 40-character Hugging Face `base_revision_sha` values will be locked in the timestamped OSF/Zenodo record before execution begins.

### 2.2 Controlled Fault Injection Matrix ($\ge 6$ Fault Classes × Severities)

Each fault class is injected deterministically at a single known ground-truth stage/factor, paired with clean control pipelines (no fault injected) to measure false-positive rate:

| # | Fault Class | Ground-Truth Causal Stage / Factor | Controlled Injection Mechanism | Severity Levels |
| :-: | :--- | :--- | :--- | :--- |
| 1 | **Swapped / Misconfigured EOS or Stop Token** | **Factor 4** (Template & Special-Token Parity) | Replace GGUF `tokenizer.ggml.eos_token_id` with `<|endoftext|>` vs. `<|im_end|>` (or omit stop token in template metadata) | Subtle (wrong turn-end ID) / Severe (missing EOS) |
| 2 | **Corrupted Chat Template Rendering** | **Factor 4** (Template Parity) | Strip system-prompt block, inject duplicate BOS (`add_bos_token=true` when template already inserts BOS), or corrupt assistant prefix delimiter in GGUF KV metadata | Mild (whitespace/role drift) / Severe (missing generation header) |
| 3 | **Naive NF4-to-FP16 QLoRA Merge** | **Stage 1 → 2** (Factor 2: Merge Distortion) | Train a QLoRA (4-bit NF4) domain adapter and compare `naive` merge onto raw FP16 base vs. `dequant_aware` merge | Low-rank (`r=8`) / High-rank (`r=64`) |
| 4 | **DoRA-to-LoRA Conversion Drift** | **Stage 1 → 2** (Factor 2: Merge Distortion) | Train a `peft` DoRA adapter (`use_dora=True`), then strip or mis-scale magnitude vectors (`m`) during naive LoRA export | Mild (scale perturbation) / Severe (magnitude drop) |
| 5 | **Uncalibrated Aggressive Quantization** | **Stage 2 → 3** (Factor 3: Pure PTQ Drift) | Quantize cleanly merged FP16 checkpoint to `Q4_K_M`, `Q3_K_S`, and `Q2_K` without importance matrix (`imatrix`) vs. `Q8_0` control | Moderate (`Q4_K_M`) / Severe (`Q3_K_S`, `Q2_K`) |
| 6 | **Tokenizer / Added-Token Drift** | **Hard Precondition (Exit Code `3`) / Factor 4** | Modify a special token mapping or pad/EOS token ID between fine-tuning save and GGUF conversion | Single special-token remap / Vocab resize mismatch |
| 7 | **Negative Control (Clean Pipeline)** | **No Regression (`PASS`)** | Clean LoRA FP16 → `dequant_aware` merge → `Q8_0` GGUF with exact template parity | Control baseline (measures false-positive rate) |

---

## 3. Baselines & Evaluation Metrics

### 3.1 Head-to-Head Baselines
1. **`posttune-audit` (`--fast` 64-prompt suite & `--full` suite):** Stage-attributed bounded `JSD`/`TVD`, `KLD_lower`, Factor 4 template gate, and Factor 5 replicate spread.
2. **Perplexity-Only Baseline:** `llama-perplexity` scalar perplexity delta on Stage 3 GGUF (and `llama-perplexity --kl-divergence` where applicable).
3. **`lm-evaluation-harness` Baseline:** Standard downstream benchmark evaluation (`gsm8k`, `ifeval`, `humaneval` / JSON validity subset) on Stage 0 and Stage 3 checkpoints.

### 3.2 Primary & Secondary Outcomes
- **Primary:** Per-stage attribution **Precision**, **Recall**, and **Macro-F1** (a run counts as a True Positive only when it both flags a regression AND assigns primary blame to the true injected causal stage/factor; Clean Controls must yield zero false-positive fault attributions).
- **Secondary:**
  - Wall-clock diagnostic runtime (seconds) and peak VRAM/RAM (GB) per method.
  - Artifact storage size (MB) vs. full-vocabulary `.kld` dumps.
  - Sensitivity curve: minimum fault severity detectable above Factor 5 replicate spread.

---

## 4. Statistical Analysis & Multiplicity Rules

- **Continuous Drift (`JSD`, `TVD`):** Prompt-clustered BCa bootstrap ($\ge 10,000$ resamples, fixed seed `20260101`) computing 95% confidence intervals per `(model, fault_class, severity)`.
- **Binary Outcomes (JSON Schema pass rate, Attribution TP/FP):** Wilson score 95% CIs and cluster-robust paired McNemar / permutation tests across prompts.
- **Multiplicity Control:** Holm-Bonferroni correction across the primary attribution family hypotheses ($\alpha = 0.05$); Benjamini-Hochberg FDR ($q = 0.05$) for exploratory per-skill breakdown tables.
- **Negative Result Commitment:** All fault classes where `posttune-audit` fails to separate stages (e.g., subtle `r=8` naive vs. dequant-aware merge within replicate spread) will be reported transparently without post-hoc threshold tuning.

---

## 5. Compute Budget & Pre-Registration Checklist

- **Estimated Compute Envelope:** ~12–18 GPU-hours total on a single 24 GB–40 GB GPU (e.g., A10G / L4 / A100) for short QLoRA/DoRA adapter training + GGUF conversions + `lm-evaluation-harness` baseline runs, plus Apple Silicon local verification.
- **Pre-Collection Timestamping Checklist:**
  - [ ] Lock exact `base_revision_sha` for all $\ge 3$ base models.
  - [ ] Lock `suite_hash` of `builtin_fast_v1.jsonl` and `--full` benchmark suite.
  - [ ] Lock `posttune-audit` commit SHA used for Study 1 evaluation.
  - [ ] Deposit frozen pre-registration PDF/Markdown on OSF / Zenodo prior to running the first injected-fault trial.
