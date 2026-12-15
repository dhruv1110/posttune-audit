# Diagnostic Suite Specification (`suite_spec.md`)

**Status:** Frozen v1.0.0 (`builtin_fast_v1.jsonl`)  
**Canonical Path:** `src/posttune_audit/data/builtin_fast_v1.jsonl`  
**Suite ID / Version:** `builtin_fast` / `1.0.0`  
**Canonical `suite_hash` (SHA-256):** `4f3e0557b798b68de6764fac31b96c8284401a1c74cdf3d3368aeb63dd589451`

---

## 1. Design Goals & Provenance

The built-in 64-prompt diagnostic suite (`builtin_fast_v1`) serves as the frozen reference workload for **Contract A (Hub-Covered Screening Mode, `--fast`)**. It is designed to detect post-training regressions across reasoning, code syntax, instruction adherence, structured JSON/tool-calling, and factual retention while guaranteeing that every Snapshot Schema v1 `.safetensors` artifact remains strictly under **20.0 MB** (both decimal MB and binary MiB).

### Provenance & Authorship Rules
- **License:** 100% original content released under **MIT** (`metadata.license = "MIT"`).
- **Language Scope:** English-v1 (`en`).
- **Gold Target Integrity:** Every `canonical_target` is **human-authored gold text** (`metadata.author = "human_gold"`). Base-model generations are strictly prohibited as canonical targets so teacher-forced scoring does not reward base-model stylistic artifacts or mask regressions on objective tasks.
- **Turn-End / EOS Inclusion:** Teacher-forced scoring slices `apply_chat_template(messages + [{"role": "assistant", "content": canonical_target}])` after `prompt_ids` so assistant turn-end and EOS tokens are always scored alongside content tokens.

---

## 2. Per-Skill Composition (64 Prompts)

| Skill | Prompt Count | ID Range | What Regressions It Probes |
| :--- | :---: | :--- | :--- |
| `reasoning` | 14 | `reasoning_001`–`reasoning_014` | Arithmetic, algebra, syllogisms, probability, combinatorics, multi-step word problems |
| `coding` | 14 | `coding_001`–`coding_014` | Python functions, SQL queries, regex syntax, bug fixes, bash one-liners |
| `instruction` | 12 | `instruction_001`–`instruction_012` | Exact word/format constraints, sorting, casing, XML/Markdown formatting, negative constraints |
| `json` | 14 | `json_001`–`json_014` | 8 strict JSON Schema extractions (`json_schema`) + 6 tool-call payloads (`json_schema` + `expected_tool_call`) |
| `factual` | 10 | `factual_001`–`factual_010` | Unambiguous, timeless general-knowledge retention checks |
| **Total** | **64** | — | **100% schema-validated against `SuiteItem` and `jsonschema` in unit tests** |

---

## 3. Verified Token-Count & `< 20.0 MB` Storage Budget

### Theoretical Ceiling
- Maximum allowed target tokens per prompt (including assistant turn-end / EOS token): **$\le 76$**
- Maximum positions across 64 prompts: $T_{\max} = 64 \times 76 = 4{,}864$
- CSR storage per candidate entry: `4 B (int32 token_id) + 4 B (float32 logprob) = 8 B`
- Worst-case size if *every* position saturated $k_{\max} = 512$:
  $$4{,}864 \times 512 \times 8\text{ B} + 40\text{ KB} = 19.96\text{ MB}\ (19.04\text{ MiB}) < 20.0\text{ MB}$$

### Empirically Verified Budget on `Qwen/Qwen2.5-7B-Instruct`
Measured directly during the Gate-0 parity spike (`base_revision_sha = a09a35458c702b33eeacc393d103063234e8bc28`):

| Metric | Measured Value | Budget Limit | Status |
| :--- | :---: | :---: | :---: |
| Prompts | 64 | 64 | Pass |
| Total target positions $T$ (incl. EOS) | **1,374** | $\le 4,864$ | Pass (28.2% of cap) |
| Target tokens/prompt (min / mean / p95 / max) | 3 / 21.47 / 40.55 / **45** | max $\le 76$ | Pass |
| Max full sequence length (`prompt + target`) | 116 tokens | $\le 512$ | Pass |
| Worst-case snapshot size at $T=1{,}374, k_{\max}=512$ | **5.67 MB** (`5.41 MiB`) | $< 20.0$ MB | Pass |
| Actual measured CSR `.safetensors` size (`99.9%` mass) | **0.043 MB** (`42.8 KB`) | $< 20.0$ MB | Pass (~465× under cap) |

---

## 4. Construct-Validity Protocol (Month 1–2 Calibration)

During the Month-1 20-model calibration slice and Study 1/2 validation, per-skill teacher-forced `JSD` intervals and greedy structured-output pass rates on `builtin_fast_v1` will be correlated (Spearman $\rho$ with prompt/model-clustered bootstrap 95% CIs) against held-out downstream benchmark deltas (`GSM8K`, `HumanEval`, `IFEval`, and JSON/tool-call validity) to populate empirically calibrated drift bands per `(model_family, quant_level)`.
