# Study 2 Pre-Registration: Stratified Community Field Audit of Public Post-Trained Exports

**Status:** Draft Pre-Registration (ready for OSF / Zenodo timestamping prior to data collection)  
**Target Execution Window:** Month 2  
**Repository:** `posttune-audit` (`v0.2.0`)

---

## 1. Research Question & Primary Hypotheses

**Question:** What is the real-world prevalence and stage-attributed root-cause distribution of silent behavioral regressions (template/EOS mismatches vs. quantization drift vs. upstream merge/adapter drift) across publicly distributed open-weight LLM fine-tunes and GGUF/MLX exports on Hugging Face?

- **H1 (Non-Trivial Prevalence of Template/EOS Mismatches):** A measurable fraction of public community GGUF exports exhibit deterministic Factor 4 chat-template or BOS/EOS/stop-token parity defects relative to their declared Hugging Face base models, detectable at zero GPU cost.
- **H2 (Separable Quantization vs. Template Failure Modes):** Among exports exhibiting elevated behavioral degradation on structured JSON/tool-calling or generation termination, Factor 4 (template/EOS defects) and Factor 3 (aggressive PTQ drift) separate cleanly as distinct failure clusters.
- **H3 (Reproducibility & Graceful Degradation):** Every audited public artifact resolves cleanly to `FULL`, `TEMPLATE-ONLY`, or `UNSUPPORTED` with an explicit reason—zero unhandled crashes across malformed or non-standard community GGUFs.

---

## 2. Stratified Sampling Protocol (`N ≈ 60` Public Models)

### 2.1 Sampling Frame & Stratification Matrix
Target sample size is **$N = 60$ SHA-pinned public Hugging Face repositories** (selected deterministically from Hugging Face Hub metadata queries frozen on the pre-registration date, sorted by 30-day downloads within each stratum to capture models actively used by practitioners):

| Stratum Dimension | Levels | Target Allocation |
| :--- | :--- | :--- |
| **Base Model Family** | Qwen2.5 (`Apache-2.0`), Mistral-7B/Nemo (`Apache-2.0`), Llama-3.1/3.2 (local base snapshot), Phi-3.5/4 or Gemma-2 (`MIT`/gated) | 15 per family (4 families × 15 = 60) |
| **Parameter Scale** | Small (`1B–4B`), Medium (`7B–9B`) | ~20 Small, ~40 Medium (fits solo compute budget) |
| **Export / Quantization Format** | GGUF `Q4_K_M` (most common), GGUF `Q8_0` / `Q5_K_M`, GGUF aggressive (`Q3_K_*` / `Q2_K`), Apple `MLX` 4-bit/8-bit | ≥ 30 `Q4_K_M`, ≥ 12 `Q5/Q8`, ≥ 10 aggressive `Q2/Q3`, ≥ 8 `MLX` |

### 2.2 Inclusion & Exclusion Criteria (Applied Before Scoring)
- **Included:**
  1. Public Hugging Face repository declaring an identifiable base model (via `base_model` YAML front-matter, `config.json`, or GGUF `general.base_model.*` metadata) at a resolvable base revision.
  2. Permitted license for non-commercial research evaluation (explicit license check logged per repo).
  3. At least one GGUF or MLX export file under `≤ 12 GB` (fitting single-GPU / 36 GB Apple Silicon memory envelope).
- **Excluded (logged with exact reason in sampling manifest):**
  1. Private or access-denied repositories; repositories with missing/corrupt truncated files.
  2. Base-model quantization mirrors where we cannot confirm whether the repo is a fine-tune vs. base quant (unless explicitly placed in the **Base-Only PTQ Reference Sub-Cohort**, capped at 12 of 60 models to distinguish pure-quant mirrors from fine-tuned exports).
  3. Duplicate re-uploads with identical file SHA-256 digests.

Every selected repository and file is pinned by `(repo_id, commit_sha, filename, file_sha256)` prior to evaluation.

---

## 3. Audit Protocol & Measurements

For each sampled artifact:
1. **Tier Classification:** Run `posttune-audit` capability check -> `FULL`, `TEMPLATE-ONLY`, or `UNSUPPORTED (reason)`.
2. **Factor 4 (Zero-GPU Template & Special-Token Parity):**
   - Extract GGUF v3 KV metadata (`tokenizer.chat_template`, `bos_token_id`, `eos_token_id`, `add_bos_token`) via `gguf_header.py` (or MLX `tokenizer_config.json`).
   - Compare rendered token IDs across all 64 `builtin_fast_v1` prompts against the declared base model's `apply_chat_template()`.
   - Record binary parity pass/fail and exact defect taxonomy (`eos_mismatch`, `duplicate_bos`, `missing_template`, `syntax_error`, `role_delimiter_drift`).
3. **Factor 3 / End-to-End Distributional Drift (for `FULL` tier):**
   - Score teacher-forced logprobs over identical `prompt_ids + canonical_target_ids` in Live Audit Mode against the pinned Stage 0 base snapshot.
   - Record two-sided `JSD` & `TVD` intervals, `KLD_lower`, top-1 flip rate, and EOS-position probability delta.
   - Compare against calibrated drift bands (`median [IQR]` per `(model_family, quant_level)`) and Factor 5 replicate spread.
4. **Greedy Structured-Output & EOS Termination Rollout (`n = 1, temperature = 0`):**
   - Measure JSON Schema validity rate on the 14 `json` items and infinite-loop / missing-EOS rate across the suite.

---

## 4. Statistical Analysis & Multiplicity Control

- **Clustered Inference:** Because models sharing a base family or upstream quantizer script are correlated, all prevalence confidence intervals and group comparisons use **family-clustered bootstrap ($\ge 10,000$ resamples, fixed seed `20260201`)** and report both overall and per-family rates.
- **Multiplicity Control:** Benjamini-Hochberg FDR control ($q = 0.05$) across all pairwise family/quant-level comparisons; Holm-Bonferroni ($\alpha = 0.05$) for primary confirmatory hypotheses (H1–H3).
- **Baseline Comparison:** Compare `posttune-audit` defect detection against perplexity-only screening on a stratified 20-model subset to quantify regressions missed by scalar perplexity.

---

## 5. Solo Compute Budget & Responsible Disclosure Protocol

- **Compute & Storage Envelope:**
  - Streaming HTTP `Range` metadata inspection for Factor 4: `< 5 MB` per model (~300 MB total).
  - Full teacher-forced scoring (`64` prompts/model) on 36 GB Apple Silicon (Metal) or single 24 GB GPU: ~1.5–3 minutes per 7B–8B model ($\approx 2–4$ compute hours total for 60 models), deleting downloaded GGUF binaries immediately after saving `< 20 MB` CSR snapshots + JSON reports (total archived footprint `< 1.5 GB`).
- **Responsible Issue-First Disclosure:**
  - When a clear, reproducible Factor 4 (template/EOS) or export defect is confirmed on a popular public repository, open a concise, evidence-backed Hugging Face discussion / GitHub issue providing the exact commit SHA, minimal reproduction command, and suggested fix—never blaming authors or filing unsolicited PRs.
- **Pre-Collection Timestamping Checklist:**
  - [ ] Freeze the 60-model `(repo_id, commit_sha, filename)` sampling manifest before downloading weights.
  - [ ] Complete license verification table for all 60 repos.
  - [ ] Deposit pre-registration and frozen manifest on OSF / Zenodo prior to running Study 2.
