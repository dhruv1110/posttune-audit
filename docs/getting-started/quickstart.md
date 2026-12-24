# Quickstart

This guide walks through three progressively richer workflows:

1. **Pure-CPU Python walkthrough** — runs anywhere in under a second with zero model downloads.
2. **CLI inspection & diffing** — inspect suites, verify snapshot integrity, and diff saved snapshots from the terminal.
3. **Cross-runtime audit (Hugging Face vs. `llama.cpp` GGUF)** — score a real base checkpoint against a quantized GGUF export.

---

## 1. Pure-CPU Python Example (No GPU Required)

Create two synthetic stage distributions, pack them into adaptive top-`k` CSR snapshots, save them as SHA-256-verified `.safetensors` + `.manifest.json` pairs, and compute exact two-sided divergence bounds:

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

# 1. Load the frozen 64-prompt built-in diagnostic suite
suite = load_suite("builtin_fast_v1")
suite_hash = compute_suite_hash(suite)
print(f"Loaded {len(suite)} prompts (suite_hash={suite_hash[:16]}...)")

# 2. Simulate teacher-forced target logits [num_target_tokens, vocab_size]
rng = np.random.default_rng(42)
base_logits = [rng.normal(0.0, 3.0, size=(12, 2000)).astype(np.float32)]
quant_logits = [base_logits[0] + rng.normal(0.0, 0.25, size=(12, 2000)).astype(np.float32)]

# 3. Pack adaptive top-k CSR snapshots (>= 99.9% probability mass, k_max=512)
snap_base = pack_adaptive_top_k(base_logits, mass_threshold=0.999, k_max=512)
snap_quant = pack_adaptive_top_k(quant_logits, mass_threshold=0.999, k_max=512)

# 4. Persist SHA-256-verified snapshots to disk
common_meta = {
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

out_dir = Path(".posttune/quickstart_demo")
save_snapshot(snap_base, {**common_meta, "stage": StageName.BASE, "dtype": "float16"}, out_dir / "stage0_base")
save_snapshot(snap_quant, {**common_meta, "stage": StageName.QUANT, "dtype": "gguf_q4_k_m"}, out_dir / "stage3_quant")

# 5. Offline Snapshot-vs-Snapshot comparison (from disk, with integrity & hash checks)
loaded_a, manifest_a = load_snapshot(out_dir / "stage0_base")
loaded_b, manifest_b = load_snapshot(out_dir / "stage3_quant")
manifest_a.check_comparable(manifest_b)
offline = compare_snapshots(loaded_a, loaded_b)

# 6. Live Audit Mode (evaluate Stage B directly on Stage A's candidate token IDs)
live_quant = extract_at_candidate_ids(quant_logits, candidate_ids_from_snapshot(snap_base))
live = compare_live(snap_base, live_quant)

print(f"Offline JSD interval: [{offline.jsd_lower_mean:.6f}, {offline.jsd_upper_mean:.6f}] nats")
print(f"Live    JSD interval: [{live.jsd_lower_mean:.6f}, {live.jsd_upper_mean:.6f}] nats (width={live.jsd_width_mean:.2e})")
print(f"KLD lower bound:      {live.kld_lower_mean:.6f} nats | Top-1 flip rate: {live.top1_flip_rate:.2%}")
```

---

## 2. CLI Walkthrough

Using the two snapshots saved above (or any Snapshot Schema v1 files):

```bash
# Inspect the frozen built-in diagnostic suite
posttune-audit suite-info

# Verify SHA-256 integrity and print manifest summary
posttune-audit inspect .posttune/quickstart_demo/stage0_base

# Diff two saved snapshots (exits with code 3 on tokenizer/suite/SHA-256 mismatch)
posttune-audit diff .posttune/quickstart_demo/stage0_base .posttune/quickstart_demo/stage3_quant

# Machine-readable JSON output for CI scripts
posttune-audit diff .posttune/quickstart_demo/stage0_base .posttune/quickstart_demo/stage3_quant --json
```

---

## 3. Cross-Runtime Audit: Hugging Face FP16 vs. `llama.cpp` GGUF

Requires `pip install -e ".[hf,llamacpp]"`:

```python
from posttune_audit import (
    candidate_ids_from_snapshot,
    compare_live,
    extract_teacher_forced_ids,
    load_suite,
)
from posttune_audit.adapters import HFAdapter, LlamaCppAdapter

# 1. Load frozen suite & tokenize once with the authoritative Stage 0 tokenizer
suite = load_suite("builtin_fast_v1")
hf = HFAdapter("Qwen/Qwen2.5-7B-Instruct", dtype="bfloat16", device="auto")

prompt_ids_list, target_ids_list = [], []
for item in suite:
    p_ids, t_ids = extract_teacher_forced_ids(hf.tokenizer, item)
    prompt_ids_list.append(p_ids)
    target_ids_list.append(t_ids)

# 2. Capture Stage 0 reference snapshot (adaptive top-k CSR, ~45 KB on disk)
snap_base = hf.score_teacher_forced(prompt_ids_list, target_ids_list)
hf.close()

# 3. Evaluate a quantized GGUF on the exact same pre-tokenized IDs & candidate sets
gguf = LlamaCppAdapter("./qwen2.5-7b-instruct-q4_k_m.gguf", n_ctx=512)
live_q4 = gguf.score_teacher_forced(
    prompt_ids_list,
    target_ids_list,
    candidate_ids_per_pos=candidate_ids_from_snapshot(snap_base),
)
gguf.close()

# 4. Report exact two-sided bounded divergence
summary = compare_live(snap_base, live_q4)
print(f"JSD: [{summary.jsd_lower_mean:.5f}, {summary.jsd_upper_mean:.5f}] nats")
print(f"TVD: [{summary.tvd_lower_mean:.5f}, {summary.tvd_upper_mean:.5f}]")
print(f"KLD lower bound: {summary.kld_lower_mean:.5f} nats | Top-1 flips: {summary.top1_flip_rate:.2%}")
```

For the full multi-quantization benchmark script (including `llama-perplexity` cross-checks and Factor 5 replicate spread), see [`scripts/run_parity_spike.py`](https://github.com/dhruv1110/posttune-audit/blob/main/scripts/run_parity_spike.py).
