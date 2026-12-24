# Reference Snapshot Hub Base-Model License Audit (`hub_license_audit.md`)

**Status:** Initial Gate-0 Audit Completed (live Hugging Face Hub API verification)  
**Policy:** Public Reference Snapshot Hub (Contract A) hosting is strictly restricted to ungated base models under permissive open-source licenses (`Apache-2.0` or `MIT`) that permit redistributing derived teacher-forced log-probability snapshots. Gated or restrictive-license models MUST use the local one-command generator (`posttune-audit snapshot create --base <repo>@<sha>`) or zero-compute `TEMPLATE-ONLY` mode.

---

## 1. Contract A — Hub-Cleared Base Models (Permissive, Ungated)

All repositories below were verified directly against the Hugging Face Hub API (`gated = false`, permissive `apache-2.0` or `mit` license) and pinned to exact commit SHAs (`base_revision_sha`):

| Model Repo ID | Pinned `base_revision_sha` | License | Gated | 30-Day Downloads (at audit) | Hub Eligibility |
| :--- | :--- | :--- | :---: | ---: | :--- |
| `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` | `apache-2.0` | No | 4,959,006 | **Cleared (Gate-0 Reference)** |
| `Qwen/Qwen2.5-1.5B-Instruct` | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` | `apache-2.0` | No | 3,523,057 | **Cleared** |
| `mistralai/Mistral-7B-Instruct-v0.3` | `c170c708c41dac9275d15a8fff4eca08d52bab71` | `apache-2.0` | No | 1,516,912 | **Cleared** |
| `Qwen/Qwen2.5-14B-Instruct` | `cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8` | `apache-2.0` | No | 329,201 | **Cleared** |
| `microsoft/phi-4` | `2db69c1c3e91a05d2c64a3185acfbaf36f744e25` | `mit` | No | 232,124 | **Cleared** |
| `HuggingFaceTB/SmolLM2-1.7B-Instruct` | `31b70e2e869a7173562077fd711b654946d38674` | `apache-2.0` | No | 214,770 | **Cleared** |
| `microsoft/Phi-3.5-mini-instruct` | `2fe192450127e6a83f7441aef6e3ca586c338b77` | `mit` | No | 131,591 | **Cleared** |
| `mistralai/Mistral-Nemo-Instruct-2407` | `04d8a90549d23fc6bd7f642064003592df51e9b3` | `apache-2.0` | No | 61,547 | **Cleared** |
| `allenai/OLMo-2-1124-7B-Instruct` | `470b1fba1ae01581f270116362ee4aa1b97f4c84` | `apache-2.0` | No | 40,322 | **Cleared** |

---

## 2. Excluded from Public Hub — Local Generator Only

Repositories below carry gated access controls or custom/research-only terms that restrict redistribution of model outputs/derived artifacts without explicit license acceptance:

| Model Repo ID | Pinned `base_revision_sha` | License / Terms | Gated | Handling in `posttune-audit` |
| :--- | :--- | :--- | :---: | :--- |
| `meta-llama/Llama-3.1-8B-Instruct` | `0e9e39f249a16976918f6564b8830bc894c89659` | `llama3.1` (Llama 3.1 Community License) | Manual | **Local Generator Only** |
| `meta-llama/Llama-3.2-3B-Instruct` | `0cb88a4f764b7a12671c53f0838cd831a0843b95` | `llama3.2` (Llama 3.2 Community License) | Manual | **Local Generator Only** |
| `google/gemma-2-9b-it` | `11c9b309abf73637e4b6f9a3fa1e92e615547819` | `gemma` (Gemma Terms of Use) | Manual | **Local Generator Only** |
| `Qwen/Qwen2.5-3B-Instruct` | `aa8e72537993ba99e69dfaafa59ed015b17504d1` | `other` (`qwen-research`, non-commercial) | No | **Local Generator Only** *(note: unlike 1.5B/7B/14B, Qwen2.5-3B is NOT Apache-2.0)* |

---

## 3. Gated / Non-Hub Model User Workflow

For any base model not hosted on the public Reference Snapshot Hub, users choose between two explicit, license-compliant paths:

1. **One-Command Local Stage-0 Snapshot Generation (Full Audit):**
   ```bash
   posttune-audit snapshot create --base meta-llama/Llama-3.1-8B-Instruct@0e9e39f249a16976918f6564b8830bc894c89659
   ```
   Computes the `< 20 MB` Stage 0 CSR snapshot once locally (using the user's own authenticated HF access) and caches it under `./.posttune/snapshots/` for all subsequent exports, sweeps, and bisections.
2. **Zero-Compute Template Parity Mode (`TEMPLATE-ONLY`):**
   ```bash
   posttune-audit check-template --base meta-llama/Llama-3.1-8B-Instruct --gguf ./my-finetune-q4_k_m.gguf
   ```
   Verifies chat-template and BOS/EOS/stop-token parity without downloading base weights or running GPU inference.

---

## 4. Revision Integrity Rule

Every Hub snapshot and local snapshot pins `base_revision_sha`, `tokenizer_hash`, and `suite_hash`. If an upstream repository pushes a silent tokenizer or chat-template commit (e.g., changing `tokenizer_config.json` on `main`), comparing a fine-tune trained on Revision B against a snapshot built on Revision A fails fast with **Exit Code `3`** rather than reporting spurious template or distributional regressions.
