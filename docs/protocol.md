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
