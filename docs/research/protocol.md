# Gate-0 Parity Spike Protocol (`protocol.md`)

**Status:** Pre-registered validation protocol prior to multi-adapter implementation  
**Schema Target:** Snapshot Schema v1 (`safetensors` CSR `float32` + JSON manifest sidecar)

---

## 1. Objective

Before expanding runtime adapters beyond the reference Hugging Face (`transformers`) and `llama.cpp` backends, empirically measure the approximation width and cross-runtime numerical behavior of the adaptive lumped-tail snapshot estimator against full-vocabulary `llama-perplexity --kl-divergence`.

All precision claims in documentation and reports must cite the empirical bounds measured under this protocol rather than unverified placeholders.

---

## 2. Estimator & Exact Bound Formulation

All distributional comparisons are evaluated strictly via **single teacher-forced forward passes** over identical token sequences `prompt_ids + canonical_target_ids` (including the assistant turn-end / EOS token). Free-generated greedy rollouts are never token-aligned for divergence scoring because conditioning prefixes diverge after the first argmax flip.

### 2.1 Candidate Set Construction

At each teacher-forced target position $t \in \{1, \dots, T\}$, a snapshot stores `float32` natural log-probabilities for the smallest top-$k_t$ vocabulary subset $S_t$ covering at least $99.9\%$ probability mass, clamped to $1 \le k_t \le 512$, together with the residual tail mass:

$$P_{\text{tail}}(t) = 1 - \sum_{v \in S_t} P_t(v)$$

### 2.2 Partition Modes

1. **Live Audit Mode (`run` / `audit_export` against Reference Snapshot A):**
   - Stage B runs in memory and evaluates exact `float32` log-probabilities at every stored token ID $v \in S_A$, yielding $Q_{\text{tail}} = 1 - \sum_{v \in S_A} Q(v)$ on the exact partition $\mathcal{I} = S_A$, $\mathcal{I}^c = \mathcal{V} \setminus S_A$.
2. **Offline Snapshot-vs-Snapshot Mode (`diff` / `bisect`):**
   - Given two pre-saved snapshots $(S_A, P_{\text{tail}})$ and $(S_B, Q_{\text{tail}})$, the vocabulary is partitioned on the common intersection $\mathcal{I} = S_A \cap S_B$ and common complement $\mathcal{I}^c = \mathcal{V} \setminus \mathcal{I}$, with exact known complement masses $P(\mathcal{I}^c) = 1 - \sum_{v \in \mathcal{I}} P(v)$ and $Q(\mathcal{I}^c) = 1 - \sum_{v \in \mathcal{I}} Q(v)$.

### 2.3 Two-Sided Intervals & Lower-Bound KLD (`float64` Accumulation)

Let $\text{JSD}_{\mathcal{I}}(P \parallel Q)$ and $\text{TVD}_{\mathcal{I}}(P, Q)$ denote the partial sums over $v \in \mathcal{I}$, and let $\text{JSD}_{\text{lower}} = \text{JSD}_{\mathcal{I}} + \text{JSD}_{\text{lump}}(\mathcal{I}^c)$ and $\text{TVD}_{\text{lower}} = \text{TVD}_{\mathcal{I}} + \frac{1}{2}|P(\mathcal{I}^c) - Q(\mathcal{I}^c)|$ denote the lumped partition divergences accumulated in `float64`:

- **Jensen-Shannon Divergence (Two-Sided Exact Interval):**
  $$\text{JSD}_{\text{lower}}(P \parallel Q) \le \text{JSD}(P \parallel Q) \le \text{JSD}_{\mathcal{I}}(P \parallel Q) + \frac{\ln 2}{2}\big(P(\mathcal{I}^c) + Q(\mathcal{I}^c)\big)$$
- **Total Variation Distance (Two-Sided Exact Interval):**
  $$\text{TVD}_{\text{lower}}(P, Q) \le \text{TVD}(P, Q) \le \text{TVD}_{\mathcal{I}}(P, Q) + \frac{1}{2}\big(P(\mathcal{I}^c) + Q(\mathcal{I}^c)\big)$$
- **Kullback-Leibler Divergence (`base || stage`, Lower Bound Only):**
  $$\hat{D}_{\text{KL}}^{\text{lower}}(P_{\text{base}} \parallel Q_{\text{stage}}) \le D_{\text{KL}}(P_{\text{base}} \parallel Q_{\text{stage}})$$
  Reported strictly as a log-sum lower bound (since $Q(v) \to 0$ on unobserved tail tokens leaves $D_{\text{KL}}$ unbounded above).

---

## 3. Experimental Matrix

- **Reference Base Model:** `Qwen/Qwen2.5-7B-Instruct` (pinned by Hugging Face commit SHA).
- **Quantization Variants:** `FP16` (reference), `Q8_0`, `Q5_K_M`, `Q4_K_M` via `llama.cpp >= v1.0.0` / `llama-cpp-python >= 0.3.38`.
- **Two-Phase Comparison:**
  1. **Phase A — Same-Runtime Estimator Isolation:** Compare full-vocabulary exact `D_KL` / `JSD` / `TVD` against the CSR snapshot estimator inside the same `llama.cpp` runtime to measure pure tail-lumping discrepancy (mean, p95, and max error per token in nats as a function of tail mass and position entropy).
  2. **Phase B — Cross-Runtime Parity:** Compare `transformers` FP16 Stage 0 snapshots against `llama.cpp` GGUF forward passes over identical pre-tokenized `input_ids`, recording intra-stage hardware kernel replicate spread across $\ge 5$ runs.

---

## 4. Snapshot Schema v1 Storage Budget

Snapshots store jagged candidate sets in a 1D CSR layout (`token_ids: int32`, `logprobs: float32`, `pos_offsets: int32`, `prompt_offsets: int32`, `tail_masses: float32`):

- Built-in diagnostic suite ceiling: `64` prompts $\times \le 76$ target tokens/prompt $\implies T \le 4{,}864$ target positions.
- Bytes per candidate entry: `4 B (int32) + 4 B (float32) = 8 B`.
- Expected size at mean $\bar{k} = 256$: $4{,}864 \times 256 \times 8\text{ B} + 40\text{ KB} \approx 10.00\text{ MB}$ ($9.54\text{ MiB}$).
- Hard worst-case ceiling at $k_{\max} = 512$ across all positions: $4{,}864 \times 512 \times 8\text{ B} + 40\text{ KB} \approx 19.96\text{ MB}$ ($19.04\text{ MiB} < 20.0\text{ MB}$).

---

## 5. Measured Gate-0 Results (`Qwen/Qwen2.5-7B-Instruct`)

Gate-0 was executed on `2026-12-15` against `Qwen/Qwen2.5-7B-Instruct` (`a09a35458c702b33eeacc393d103063234e8bc28`) on `builtin_fast_v1` (`64` prompts, `1,374` target+EOS positions, max target length `45` tokens). Full tables and artifact SHA-256 digests are recorded in [`docs/research/parity_results.md`](parity_results.md):

- **Verified Storage Budget:** Actual `.safetensors` snapshots measure **`0.040–0.045 MB` (`~42 KB`)** across all variants (`mean k ≈ 2.6–3.0`, `p95 k ≈ 5–6`, `max k = 512`) — **~20,000× smaller** than `llama-perplexity`'s `853.1 MB` `.kld` dump on the identical 64-prompt corpus and well under the `20.0 MB` hard cap.
- **Exact Containment & Bound Width (Phase A, Same-Runtime `llama.cpp`):**
  - **100.0% (`1,374 / 1,374`)** interval containment for both `JSD` and `TVD`, and **100.0%** finite `KLD_lower <= KLD_true` soundness across `{Q8_0, Q5_K_M, Q4_K_M}` in both Live Audit and Offline Intersection modes.
  - Live-mode mean `JSD` interval widths measure **`7.77e-5` nats (`Q8_0`)**, **`8.20e-5` nats (`Q5_K_M`)**, and **`8.11e-5` nats (`Q4_K_M`)** (`p95 ≤ 5.90e-4` nats).
  - Live-mode `KLD_lower` tracks exact full-vocabulary `KLD` to within **`3.8e-7` nats (`Q8_0`)**, **`9.9e-6` nats (`Q5_K_M`)**, and **`4.2e-5` nats (`Q4_K_M`)** on average.
- **Cross-Runtime Floor & Replicate Spread (Phase B):**
  - Factor 5 intra-runtime replicate spread ($R = 5$ runs) is **`0.000`** on both `llama.cpp` Metal (`FP16`) and `transformers` MPS (`bfloat16`).
  - Cross-runtime `transformers` (`bfloat16` MPS) vs. `llama.cpp` (`FP16` Metal) exhibits a non-zero cross-runtime floor of **`JSD ∈ [0.00396, 0.00404]`** (`Q5_K_M`: `[0.00516, 0.00525]`, `Q4_K_M`: `[0.00679, 0.00688]`), confirming that cross-runtime audits must be interpreted relative to empirically calibrated runtime baselines rather than zero.
