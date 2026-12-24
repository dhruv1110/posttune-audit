# posttune-audit

**Pinpoint which post-training stage broke your LLM — using ~42 KB portable snapshots instead of gigabyte KL dumps.**

When you fine-tune an open-weight LLM (LoRA / QLoRA / DoRA), merge the adapter, and export or quantize it (`llama.cpp` GGUF, Ollama, Apple `mlx-lm`), training loss can look great while the final exported model silently degrades — dropping JSON/tool-call accuracy, losing reasoning quality, or entering generation loops from chat-template / EOS mismatches.

`posttune-audit` isolates *where* the regression entered your pipeline:

```text
Stage 0: Base Model (HF FP16 / BF16)
   │  Factor 1: Fine-tuning shift & forgetting
   ▼
Stage 1: Adapter in Training Config (LoRA / QLoRA / DoRA)
   │  Factor 2: Adapter merge distortion
   ▼
Stage 2: Merged Full-Precision Checkpoint
   │  Factor 3: Pure quantization drift  |  Factor 4: Chat-template / EOS mismatch
   ▼
Stage 3: Quantized Export (GGUF / MLX / Ollama)
```

---

## Why `posttune-audit`?

| Tool | Artifact Size (64 prompts) | Cross-Runtime (HF ↔ GGUF) | Stage-by-Stage Attribution | Exact Bounds |
| :--- | :---: | :---: | :---: | :---: |
| `llama-perplexity --kl-divergence` | `853 MB` `.kld` dump | GGUF only | No | Full vocab (GGUF only) |
| `lm-evaluation-harness` | N/A (benchmark scores) | Separate runs | No | No |
| **`posttune-audit`** | **`~42 KB`** (`.safetensors`, `< 20 MB` cap) | **Yes** | **Yes** | **Exact 2-sided JSD/TVD + sound KLD lower bound** |

Validated on `Qwen/Qwen2.5-7B-Instruct` (`FP16`, `Q8_0`, `Q5_K_M`, `Q4_K_M`): **100.0% (`1,374 / 1,374`)** two-sided interval containment and finite `KLD_lower <= KLD_true` soundness, with Live Mode mean `JSD` interval width `~8e-5` nats — see [`docs/research/parity_results.md`](docs/research/parity_results.md).

---

## Project Status (`0.1.0.dev0`)

`posttune-audit` is in early alpha (`0.1.0.dev0`) with the core snapshot engine, divergence math, base adapters, and offline CLI working today:

| Capability | Status | Interface |
| :--- | :---: | :--- |
| Frozen 64-prompt human-gold diagnostic suite (`builtin_fast_v1`) | **Ready** | `load_suite()` / `posttune-audit suite-info` |
| Compact CSR `safetensors` snapshots + SHA-256 manifest verification | **Ready** | `pack_adaptive_top_k()`, `save_snapshot()`, `load_snapshot()`, `posttune-audit inspect` |
| Exact `float64` bounded `JSD`/`TVD` intervals & `KLD` lower bounds | **Ready** | `compare_live()`, `compare_snapshots()`, `posttune-audit diff` |
| Base Hugging Face (`transformers`) & `llama.cpp` GGUF adapters | **Ready** | `HFAdapter`, `LlamaCppAdapter` |
| PEFT / QLoRA / DoRA Stage 1–2 loading & merge auditing | *Planned (`v0.1.0`)* | [`docs/concepts/stage_semantics.md`](docs/concepts/stage_semantics.md) |
| Zero-GPU chat-template & BOS/EOS parity gate (`check-template`) | *Planned (`v0.1.0`)* | [`docs/concepts/stage_semantics.md`](docs/concepts/stage_semantics.md) |
| Apple `mlx-lm` & Ollama adapters, `bisect` merge × quant counterfactual | *Planned (`v0.1.0`–`v0.2.0`)* | [`docs/concepts/stage_semantics.md`](docs/concepts/stage_semantics.md) |

---

## Installation

Requires **Python 3.10 – 3.12**. The core install is pure-CPU and lightweight; install optional runtime extras only when scoring live checkpoints:

```bash
# Pure-CPU core (suite, snapshots, bounded divergence engine, CLI)
pip install -e .

# Optional model backends & dev tooling
pip install -e ".[hf]"          # Hugging Face transformers / torch / peft
pip install -e ".[llamacpp]"    # llama.cpp GGUF via llama-cpp-python >= 0.3.38
pip install -e ".[mlx]"         # Apple Silicon mlx-lm (macOS arm64)
pip install -e ".[dev]"         # ruff, mypy, pytest, pytest-cov, mkdocs-material
```

---

## Quickstart Examples

### 1. Pure-CPU Python Example (Runs Anywhere, Zero GPU Required)

Pack two stage logit distributions into compact CSR `safetensors` snapshots, verify SHA-256 integrity on disk, and compute both **Offline Snapshot-vs-Snapshot** and **Live Audit** bounded divergences:

```python
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

from posttune_audit import (
    StageName,
    __version__,
    candidate_ids_from_snapshot,
    compare_live,
    compare_snapshots,
    compute_suite_hash,
    extract_at_candidate_ids,
    load_snapshot,
    load_suite,
    pack_adaptive_top_k,
    save_snapshot,
)

# Load the frozen 64-prompt built-in suite
suite = load_suite("builtin_fast_v1")
suite_hash = compute_suite_hash(suite)
print(f"Loaded {len(suite)} prompts (suite_hash={suite_hash[:16]}...)")

# Simulate teacher-forced target logits [num_target_tokens, vocab_size]
rng = np.random.default_rng(42)
base_logits = [rng.normal(0.0, 3.0, size=(12, 2000)).astype(np.float32)]
quant_logits = [base_logits[0] + rng.normal(0.0, 0.25, size=(12, 2000)).astype(np.float32)]

# Pack adaptive top-k CSR snapshots (>= 99.9% probability mass, k_max=512)
snap_base = pack_adaptive_top_k(base_logits, mass_threshold=0.999, k_max=512)
snap_quant = pack_adaptive_top_k(quant_logits, mass_threshold=0.999, k_max=512)

# Save SHA-256-verified .safetensors + .manifest.json pairs
meta = {
    "base_repo_id": "Qwen/Qwen2.5-7B-Instruct",
    "base_revision_sha": "a09a35458c702b33eeacc393d103063234e8bc28",
    "tokenizer_hash": "954c43fc3954ba7da3c5d630a8d0ccf67e13db9b7a3cd6a2fd5fa1bd3263b1db",
    "suite_id": "builtin_fast",
    "suite_version": "1.0.0",
    "suite_hash": suite_hash,
    "runtime_versions": {"demo": "1.0"},
    "device_class": "cpu",
    "package_version": __version__,
    "created_at": datetime.now(timezone.utc),
}
out = Path(".posttune/readme_demo")
save_snapshot(snap_base, {**meta, "stage": StageName.BASE, "dtype": "float16"}, out / "stage0_base")
save_snapshot(snap_quant, {**meta, "stage": StageName.QUANT, "dtype": "gguf_q4_k_m"}, out / "stage3_quant")

# Offline comparison from disk (checks SHA-256 + tokenizer/suite comparability)
loaded_a, manifest_a = load_snapshot(out / "stage0_base")
loaded_b, manifest_b = load_snapshot(out / "stage3_quant")
manifest_a.check_comparable(manifest_b)
offline = compare_snapshots(loaded_a, loaded_b)

# Live Audit Mode (evaluate Stage B directly on Stage A's stored candidate IDs)
live_quant = extract_at_candidate_ids(quant_logits, candidate_ids_from_snapshot(snap_base))
live = compare_live(snap_base, live_quant)

print(f"Offline JSD: [{offline.jsd_lower_mean:.6f}, {offline.jsd_upper_mean:.6f}] nats")
print(f"Live    JSD: [{live.jsd_lower_mean:.6f}, {live.jsd_upper_mean:.6f}] nats (width={live.jsd_width_mean:.2e})")
print(f"KLD lower:   {live.kld_lower_mean:.6f} nats | Top-1 flip rate: {live.top1_flip_rate:.2%}")
```

Sample output:

```text
Loaded 64 prompts (suite_hash=4f3e0557b798b68d...)
Offline JSD: [0.006836, 0.016503] nats
Live    JSD: [0.006855, 0.015724] nats (width=8.87e-03)
KLD lower:   0.027566 nats | Top-1 flip rate: 25.00%
```

### 2. CLI Example

Inspect the built-in suite, verify snapshot integrity, and diff saved snapshots directly from the terminal (supports `--json` for CI scripts; exits with code `3` on SHA-256 tampering or tokenizer/suite mismatch):

```bash
posttune-audit suite-info
posttune-audit inspect .posttune/readme_demo/stage0_base
posttune-audit diff .posttune/readme_demo/stage0_base .posttune/readme_demo/stage3_quant --json
```

### 3. Cross-Runtime Audit: Hugging Face Checkpoint vs. `llama.cpp` GGUF

Requires `pip install -e ".[hf,llamacpp]"`:

```python
from posttune_audit import (
    candidate_ids_from_snapshot,
    compare_live,
    extract_teacher_forced_ids,
    load_suite,
)
from posttune_audit.adapters import HFAdapter, LlamaCppAdapter

# Tokenize the frozen suite once with the Stage 0 tokenizer
suite = load_suite("builtin_fast_v1")
hf = HFAdapter("Qwen/Qwen2.5-7B-Instruct", dtype="bfloat16", device="auto")
prompts, targets = zip(*(extract_teacher_forced_ids(hf.tokenizer, item) for item in suite))

# Capture Stage 0 reference snapshot (~45 KB on disk)
snap_base = hf.score_teacher_forced(list(prompts), list(targets))
hf.close()

# Score a quantized GGUF on the exact same pre-tokenized IDs & candidate sets
gguf = LlamaCppAdapter("./qwen2.5-7b-instruct-q4_k_m.gguf", n_ctx=512)
live_q4 = gguf.score_teacher_forced(
    list(prompts),
    list(targets),
    candidate_ids_per_pos=candidate_ids_from_snapshot(snap_base),
)
gguf.close()

summary = compare_live(snap_base, live_q4)
print(f"JSD: [{summary.jsd_lower_mean:.5f}, {summary.jsd_upper_mean:.5f}] nats")
print(f"TVD: [{summary.tvd_lower_mean:.5f}, {summary.tvd_upper_mean:.5f}]")
print(f"KLD lower: {summary.kld_lower_mean:.5f} nats | Top-1 flips: {summary.top1_flip_rate:.2%}")
```

---

## Codebase & Documentation Map

```text
posttune-audit/
├── src/posttune_audit/
│   ├── __init__.py              # Top-level public Python API
│   ├── cli.py                   # Typer CLI (suite-info, inspect, diff, --version)
│   ├── core/
│   │   ├── schemas.py           # Snapshot Schema v1 Pydantic contracts & CSR StageLogprobs
│   │   ├── suite.py             # Diagnostic JSONL suite loading & teacher-forced token slicing
│   │   ├── packing.py           # float64 stable_log_softmax & adaptive top-k CSR packing
│   │   ├── snapshot.py          # .safetensors + SHA-256 .manifest.json I/O & summaries
│   │   └── hashing.py           # Deterministic SHA-256 hashing (suite, tokenizer, chat template)
│   ├── metrics/
│   │   └── divergence.py        # Exact float64 Live & Offline bounded JSD/TVD + KLD_lower engine
│   ├── adapters/
│   │   ├── base.py              # Structural RuntimeAdapter Protocol
│   │   ├── hf.py                # HFAdapter (lazy transformers/torch import)
│   │   └── llamacpp.py          # LlamaCppAdapter (lazy llama-cpp-python chunked scoring)
│   └── data/
│       └── builtin_fast_v1.jsonl # Frozen 64-prompt MIT human-gold diagnostic suite
├── docs/
│   ├── getting-started/         # Installation & Quickstart guides
│   ├── concepts/                # Methodology, Stage 0–3 semantics, Suite spec
│   └── research/                # Gate-0 protocol, empirical parity results, Hub audit, studies
├── scripts/
│   └── run_parity_spike.py      # Reproducible Gate-0 Qwen2.5-7B-Instruct benchmark runner
└── tests/unit/                  # Pure-CPU unit & contract tests (ruff, mypy, pytest --cov)
```

### Documentation Links

- **Getting Started:** [Installation](docs/getting-started/installation.md) · [Quickstart](docs/getting-started/quickstart.md)
- **Concepts & Specs:** [Methodology & Bounds](docs/concepts/methodology.md) · [Pipeline Stage Semantics](docs/concepts/stage_semantics.md) · [Diagnostic Suite Spec](docs/concepts/suite_spec.md)
- **Research & Benchmarks:** [Gate-0 Protocol](docs/research/protocol.md) · [Empirical Parity Results](docs/research/parity_results.md) · [Hub License Audit](docs/research/hub_license_audit.md) · [Study 1](docs/research/studies/study1_preregistration.md) · [Study 2](docs/research/studies/study2_preregistration.md)

---

## Development & Verification

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

ruff check src tests scripts
ruff format --check src tests scripts
mypy src tests
pytest --cov=posttune_audit --cov-branch --cov-fail-under=85
mkdocs build --strict
```

## License

MIT — see [`LICENSE`](LICENSE).
