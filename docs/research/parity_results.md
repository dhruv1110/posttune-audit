# Snapshot validation results

All containment and lower-bound checks in this report used an absolute tolerance of `1e-5`. The compact and full-file formats cover different token positions. Their file sizes describe these specific workloads.

**Execution Timestamp (UTC):** `2026-12-15T02:55:25Z`  
**Protocol Reference:** [`docs/research/protocol.md`](protocol.md)  
**Reproduction Command:**
```bash
.venv/bin/python scripts/run_parity_spike.py --out-dir .posttune/gate0_spike --replicates 5 --hf-dtype bfloat16
```

---

## 1. Environment & Pinned Artifacts

| Field | Value |
| :--- | :--- |
| **Platform / Hardware** | `macOS-26.6-arm64` (Apple Silicon, 36 GB Unified Memory) |
| **Python / Package** | Python `3.12.16`, `posttune-audit 0.1.0.dev0` |
| **HF Stack** | `transformers 5.27.1`, `torch 2.15.0` (MPS, `bfloat16`) |
| **`llama.cpp` Stack** | `llama-cpp-python 0.3.38` (Metal), Homebrew `llama.cpp 1.1.1` (`llama-perplexity`, `llama-quantize`) |
| **Base Checkpoint** | `Qwen/Qwen2.5-7B-Instruct` @ `a09a35458c702b33eeacc393d103063234e8bc28` |
| **GGUF Source Repo** | `Qwen/Qwen2.5-7B-Instruct-GGUF` (4-shard FP16 merged via `llama-gguf-split`, then quantized via `llama-quantize`) |
| **`tokenizer_hash`** | `954c43fc3954ba7da3c5d630a8d0ccf67e13db9b7a3cd6a2fd5fa1bd3263b1db` |
| **`chat_template_hash`** | `cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f` |
| **Diagnostic Suite** | `builtin_fast` `v1.0.0` (`64` prompts, `1,374` target+EOS positions, `suite_hash = 4f3e0557b798b68de6764fac31b96c8284401a1c74cdf3d3368aeb63dd589451`) |

### Pinned GGUF Artifacts
- `FP16` (`15.238 GB`): SHA-256 `9bb32dfcb44385755f0e9118daccfdd655a176e6cfa3735a85afd47666d5e079`
- `Q8_0` (`8.099 GB`): SHA-256 `b7198628b54e7c4e450c14b3cd21adf0e2833dfea5959c5b4f1a662c4ffb6156`
- `Q5_K_M` (`5.445 GB`): SHA-256 `fa27c1eca86a8a7b26c042119df592df330c04ddefaa50359d4e146f8d530789`
- `Q4_K_M` (`4.683 GB`): SHA-256 `b63edbf069b47172f2ccf9fba64a10a7edd6ea717bf9284520ae78c0a8fdab29`

---

## 2. Verified Snapshot Storage Budget (`< 20.0 MB` Gate)

On `builtin_fast_v1` (`64` prompts, `1,374` target+EOS positions, max target length `45` tokens $\le 76$ cap, `n_ctx = 512`):

| Snapshot Artifact | Size (Bytes) | Size (MB) | Mean $k_t$ | p95 $k_t$ | Max $k_t$ | Mean Tail Mass | Score Time (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `llamacpp_fp16.safetensors` | 42,784 | **0.0428** | 2.83 | 5.0 | 512 | `1.12e-4` | 5.15 |
| `llamacpp_q8_0.safetensors` | 42,368 | **0.0424** | 2.80 | 5.4 | 512 | `1.11e-4` | 4.81 |
| `llamacpp_q5_k_m.safetensors` | 39,976 | **0.0400** | 2.58 | 6.0 | 512 | `1.10e-4` | 4.99 |
| `llamacpp_q4_k_m.safetensors` | 41,320 | **0.0413** | 2.70 | 5.0 | 512 | `1.06e-4` | 4.78 |
| `hf_bfloat16.safetensors` | 44,832 | **0.0448** | 3.02 | 5.0 | 512 | `1.09e-4` | 7.36 |
| *Reference: `llama-perplexity` `.kld` dump* | *853,124,000* | ***853.124*** | *152,064* | *152,064* | *152,064* | *0* | — |

**Key Result:** Our CSR `.safetensors` snapshots average **~42 KB (`0.042 MB`)** — compared with `llama-perplexity`'s `853.1 MB` `.kld` dump on the same prompts with different scored positions and **~465× below** the hard `20.0 MB` worst-case cap.

---

## 3. Phase A — Same-Runtime Estimator Isolation (`llama.cpp` FP16 vs. Quants)

Evaluated over all `1,374` target+EOS positions against exact `float64` full-vocabulary `JSD`, `TVD`, and `D_KL(P_fp16 || Q_quant)`:

### 3.1 Live Audit Mode ($\mathcal{I} = S_A$, Zero Intersection Loss)

| Quant | True Mean JSD | Bounded JSD `[lo, hi]` | Mean JSD Width (nats) | p95 JSD Width | JSD Contain. | TVD Contain. | True Mean KLD | `KLD_lower` Mean | Mean KLD Gap | KLD Sound. | Top-1 Flip |
| :--- | ---: | :--- | ---: | ---: | :---: | :---: | ---: | ---: | ---: | :---: | ---: |
| `Q8_0` | `4.51e-5` | `[4.50e-5, 1.23e-4]` | `7.77e-5` | `5.56e-4` | **100.0%** | **100.0%** | `1.81e-4` | `1.81e-4` | `3.80e-7` | **100.0%** | 0.29% |
| `Q5_K_M` | `2.26e-3` | `[2.26e-3, 2.34e-3]` | `8.20e-5` | `5.90e-4` | **100.0%** | **100.0%** | `9.06e-3` | `9.05e-3` | `9.86e-6` | **100.0%** | 1.38% |
| `Q4_K_M` | `4.96e-3` | `[4.95e-3, 5.04e-3]` | `8.11e-5` | `5.76e-4` | **100.0%** | **100.0%** | `2.55e-2` | `2.55e-2` | `4.15e-5` | **100.0%** | 2.26% |

### 3.2 Offline Snapshot-vs-Snapshot Mode ($\mathcal{I} = S_A \cap S_B$)

| Quant | True Mean JSD | Bounded JSD `[lo, hi]` | Mean JSD Width (nats) | p95 JSD Width | JSD Contain. | TVD Contain. | True Mean KLD | `KLD_lower` Mean | Mean KLD Gap | KLD Sound. |
| :--- | ---: | :--- | ---: | ---: | :---: | :---: | ---: | ---: | ---: | :---: |
| `Q8_0` | `4.51e-5` | `[4.50e-5, 1.26e-4]` | `8.13e-5` | `5.85e-4` | **100.0%** | **100.0%** | `1.81e-4` | `1.81e-4` | `4.30e-7` | **100.0%** |
| `Q5_K_M` | `2.26e-3` | `[2.26e-3, 2.36e-3]` | `1.00e-4` | `7.16e-4` | **100.0%** | **100.0%** | `9.06e-3` | `9.04e-3` | `1.69e-5` | **100.0%** |
| `Q4_K_M` | `4.96e-3` | `[4.95e-3, 5.06e-3]` | `1.17e-4` | `8.03e-4` | **100.0%** | **100.0%** | `2.55e-2` | `2.50e-2` | `5.57e-4` | **100.0%** |

### 3.3 Upstream `llama-perplexity --kl-divergence` Cross-Check

Upstream `llama-perplexity` evaluates every token in the rendered 64-prompt text file (including prompt tokens), whereas `posttune-audit` scores assistant target + EOS positions only. Both track identically in scale and monotonic ordering:

| Quant | `llama-perplexity` Mean KLD (full file) | `llama-perplexity` p95 KLD | `llama-perplexity` Max KLD | `posttune-audit` Exact Target KLD (Mean / p95 / Max) |
| :--- | ---: | ---: | ---: | :--- |
| `Q8_0` | `0.000222 ± 0.000018` | `0.001100` | `0.023866` | `0.000181` / `0.000827` / `0.023262` |
| `Q5_K_M` | `0.008329 ± 0.000730` | `0.038297` | `0.863345` | `0.009060` / `0.033112` / `0.869159` |
| `Q4_K_M` | `0.030793 ± 0.002690` | `0.156431` | `3.910518` | `0.025528` / `0.098328` / `2.829259` |

### 3.4 Numerical Defect Caught & Resolved by Gate-0 Spike
During the initial Gate-0 run, computing residual tail mass via `1.0 - sum(exp(lp32))` suffered `float32` catastrophic cancellation at 1 ultra-peaked position (position `893` in `Q4_K_M`), clamping a true positive tail mass (`~1e-9`) to `0.0` and causing `KLD_lower = +inf`. Replacing subtraction-from-1 with direct `float64` complement summation over excluded vocabulary tokens (`snapshot.py`) and positive-sum complement accumulation (`divergence.py`) eliminated the defect completely, restoring **100.0% (`1,374 / 1,374`)** finite KLD lower-bound soundness (locked by a dedicated regression test in `tests/unit/test_divergence.py`).

---

## 4. Phase B — Cross-Runtime Parity & Factor 5 Replicate Spread

### 4.1 Factor 5 Intra-Runtime Replicate Hardware Spread ($R = 5$ Identical Runs)

| Runtime / Backend | Dtype | Replicates ($R$) | Median Replicate JSD | Max Replicate JSD | Max Replicate TVD |
| :--- | :--- | :---: | ---: | ---: | ---: |
| `llama-cpp-python 0.3.38` (Metal) | `gguf_f16` | 5 | `0.000e+00` | `0.000e+00` | `0.000e+00` |
| `transformers 5.27.1` / `torch 2.15.0` (MPS) | `bfloat16` | 5 | `0.000e+00` | `0.000e+00` | `0.000e+00` |

### 4.2 Cross-Runtime Parity (`transformers` MPS `bfloat16` Stage 0 vs. `llama.cpp` Metal GGUFs)

| Target GGUF | Live Mode JSD `[lo, hi]` | Mean Width | Live Mode TVD `[lo, hi]` | Live Mode `KLD_lower` (Mean / p95) | Top-1 Flip Rate |
| :--- | :--- | ---: | :--- | :--- | ---: |
| `FP16` *(cross-runtime floor)* | `[0.00396, 0.00404]` | `8.11e-5` | `[0.01784, 0.01793]` | `0.01941` / `0.06686` | 1.75% |
| `Q8_0` | `[0.00392, 0.00400]` | `8.11e-5` | `[0.01773, 0.01782]` | `0.01954` / `0.06127` | 1.46% |
| `Q5_K_M` | `[0.00516, 0.00525]` | `8.31e-5` | `[0.02112, 0.02120]` | `0.02821` / `0.09332` | 2.26% |
| `Q4_K_M` | `[0.00679, 0.00688]` | `8.36e-5` | `[0.02470, 0.02478]` | `0.03586` / `0.22670` | 2.26% |

**Key Engineering Takeaway for Month 1 Calibration:**
While intra-runtime replicate spread is `0.0` on Apple Silicon Metal/MPS, the **cross-runtime kernel/conversion floor** between `transformers` (`bfloat16` MPS) and `llama.cpp` (`FP16` Metal) is non-negligible (`JSD ≈ 0.0040`, vs. `0.000045` for same-runtime `FP16 → Q8_0`). Consequently, Stage 3 PTQ attribution should either compare against a same-runtime FP16 GGUF reference (for pure PTQ isolation) or evaluate cross-runtime drift against the empirically calibrated cross-runtime baseline bands populated in Month 1.
