# Model access and licensing notes

This historical inventory helped select examples. No reference service is running. The recorded labels reflect a planning decision at the time of the audit. Check current model terms and permissions before sharing any files.

## 1. Public models considered for reference snapshots

All repositories below were verified directly against the Hugging Face Hub API (`gated = false`, permissive `apache-2.0` or `mit` license) and pinned to exact commit SHAs (`base_revision_sha`):

| Model Repo ID | Pinned `base_revision_sha` | License | Gated | 30-Day Downloads (at audit) | Original plan |
| :--- | :--- | :--- | :---: | ---: | :--- |
| `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` | `apache-2.0` | No | 4,959,006 | **Pilot reference** |
| `Qwen/Qwen2.5-1.5B-Instruct` | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` | `apache-2.0` | No | 3,523,057 | **Candidate** |
| `mistralai/Mistral-7B-Instruct-v0.3` | `c170c708c41dac9275d15a8fff4eca08d52bab71` | `apache-2.0` | No | 1,516,912 | **Candidate** |
| `Qwen/Qwen2.5-14B-Instruct` | `cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8` | `apache-2.0` | No | 329,201 | **Candidate** |
| `microsoft/phi-4` | `2db69c1c3e91a05d2c64a3185acfbaf36f744e25` | `mit` | No | 232,124 | **Candidate** |
| `HuggingFaceTB/SmolLM2-1.7B-Instruct` | `31b70e2e869a7173562077fd711b654946d38674` | `apache-2.0` | No | 214,770 | **Candidate** |
| `microsoft/Phi-3.5-mini-instruct` | `2fe192450127e6a83f7441aef6e3ca586c338b77` | `mit` | No | 131,591 | **Candidate** |
| `mistralai/Mistral-Nemo-Instruct-2407` | `04d8a90549d23fc6bd7f642064003592df51e9b3` | `apache-2.0` | No | 61,547 | **Candidate** |
| `allenai/OLMo-2-1124-7B-Instruct` | `470b1fba1ae01581f270116362ee4aa1b97f4c84` | `apache-2.0` | No | 40,322 | **Candidate** |

---

## 2. Models reserved for local use

The original audit excluded these models from any public sharing plan.

| Model Repo ID | Pinned `base_revision_sha` | License / Terms | Gated | Handling in `posttune-audit` |
| :--- | :--- | :--- | :---: | :--- |
| `meta-llama/Llama-3.1-8B-Instruct` | `0e9e39f249a16976918f6564b8830bc894c89659` | `llama3.1` (Llama 3.1 Community License) | Manual | **Local Generator Only** |
| `meta-llama/Llama-3.2-3B-Instruct` | `0cb88a4f764b7a12671c53f0838cd831a0843b95` | `llama3.2` (Llama 3.2 Community License) | Manual | **Local Generator Only** |
| `google/gemma-2-9b-it` | `11c9b309abf73637e4b6f9a3fa1e92e615547819` | `gemma` (Gemma Terms of Use) | Manual | **Local Generator Only** |
| `Qwen/Qwen2.5-3B-Instruct` | `aa8e72537993ba99e69dfaafa59ed015b17504d1` | `other` (`qwen-research`, non-commercial) | No | **Local Generator Only** *(note: unlike 1.5B/7B/14B, Qwen2.5-3B is NOT Apache-2.0)* |

---

## 3. Current workflow

This inventory is a historical planning record. There is no hosted reference service in this release. Check the source model terms and permissions before sharing a bundle. The tool does not grant or verify redistribution rights.

Use [local reference creation](../getting-started/model-checks.md) with an authorized account, or [check local configuration files](../getting-started/publishing.md) without running the model. Only the optional model loader uses your Hugging Face account. Remote header inspection is limited to public files.
