# How saved predictions work

For a short explanation of the measures, start with [How to read a model comparison](../getting-started/results.md).

The reference stores likely next tokens and the total probability of all omitted choices. Bounds describe what those omitted choices could change. They are not statistical confidence intervals. The equations assume exact probabilities. Storage uses 32-bit values and calculations use 64-bit values. The [benchmark](../research/parity_results.md) checks containment with a numerical tolerance of `1e-5`.

---

## 1. Why both models see the same preceding words

When comparing two checkpoints $P$ and $Q$ across a prompt suite, free-generated rollouts diverge immediately after the first argmax token flip — making token-by-token probability comparison invalid.

Instead, `posttune-audit` runs a **single teacher-forced forward pass** over identical pre-tokenized sequences `prompt_ids + canonical_target_ids` (including the assistant turn-end / EOS token):

- Every target position $t \in \{1, \dots, T\}$ sees the exact same conditioning prefix across all stages and runtimes.
- Including turn-end / EOS tokens measures the probability of stopping at a fixed answer boundary. Test actual stopping separately.
- Passing token IDs directly bypasses chat rendering. Different engines, conversions or numerical precision can still change predictions.

---

## 2. Adaptive Top-$k$ CSR Snapshot Format (Snapshot Schema v1)

Full-vocabulary logits for 150k-token vocabularies are massive (`~853 MB` even on 64 prompts). Most language model next-token distributions are sharp: `99.9%` of probability mass typically concentrates in only `3–10` tokens.

At each target position $t$, `posttune-audit` computes `float64` natural log-softmax and stores:

- The smallest top-$k_t$ candidate subset $S_t$ covering at least **$99.9\%$ probability mass**, clamped to $1 \le k_t \le 512$.
- The exact residual tail mass $P_{\text{tail}}(t) = \sum_{v \notin S_t} P_t(v)$, summed **directly over excluded tokens in `float64`** (avoiding `1.0 - sum(kept)` catastrophic cancellation on ultra-peaked logits).

The variable-length candidate sets are packed into five contiguous 1D Compressed Sparse Row (CSR) arrays inside a single `.safetensors` file:

| Tensor | Dtype | Shape | Role |
| :--- | :--- | :--- | :--- |
| `token_ids` | `int32` | `[total_entries]` | Candidate vocabulary IDs per position |
| `logprobs` | `float32` | `[total_entries]` | Natural log-probabilities for each candidate |
| `pos_offsets` | `int32` | `[num_positions + 1]` | CSR slice boundaries into `token_ids` / `logprobs` |
| `prompt_offsets` | `int32` | `[num_prompts + 1]` | Target-position boundaries per prompt |
| `tail_masses` | `float32` | `[num_positions]` | Exact `float64`-summed residual mass outside $S_t$ |

Every `.safetensors` payload is paired with a `<prefix>.manifest.json` sidecar containing its SHA-256 digest (`artifact_sha256`), pinned `base_revision_sha`, `tokenizer_hash`, `suite_hash`, and runtime provenance. On `Qwen/Qwen2.5-7B-Instruct` (`builtin_fast_v1`), a full snapshot is only **~42 KB** (hard worst-case ceiling `< 20.0 MB`).

---

## 3. Two Comparison Modes & Exact Two-Sided Bounds

All divergence accumulations run in `float64` over a common partition $(\mathcal{I}, \mathcal{I}^c)$ where $\mathcal{I}^c = \mathcal{V} \setminus \mathcal{I}$:

1. **Live Audit Mode (`compare_live`)** — When Stage $B$ runs in memory against saved Snapshot $A$, Stage $B$ evaluates log-probabilities at every token $v \in S_A$, giving $\mathcal{I} = S_A$ with zero intersection loss.
2. **Offline Snapshot-vs-Snapshot Mode (`compare_snapshots` / `posttune-audit diff`)** — When comparing two pre-saved snapshots on disk, the common partition is the per-position intersection $\mathcal{I} = S_A \cap S_B$, with complement masses $P(\mathcal{I}^c)$ and $Q(\mathcal{I}^c)$ summed positively from excluded candidates plus stored `tail_masses`.

From any common partition $(\mathcal{I}, \mathcal{I}^c)$, data-processing inequality (lumping $\mathcal{I}^c$ into one bin) gives exact lower bounds, while assuming disjoint support on $\mathcal{I}^c$ gives exact upper bounds for bounded metrics:

- **Jensen-Shannon Divergence (Two-Sided Exact Interval, in nats):**

$$\text{JSD}_{\text{lower}}(P \parallel Q) \le \text{JSD}(P \parallel Q) \le \text{JSD}_{\mathcal{I}}(P \parallel Q) + \frac{\ln 2}{2}\big(P(\mathcal{I}^c) + Q(\mathcal{I}^c)\big)$$

- **Total Variation Distance (Two-Sided Exact Interval):**

$$\text{TVD}_{\text{lower}}(P, Q) \le \text{TVD}(P, Q) \le \text{TVD}_{\mathcal{I}}(P, Q) + \frac{1}{2}\big(P(\mathcal{I}^c) + Q(\mathcal{I}^c)\big)$$

- **Kullback-Leibler Divergence (Sound Lower Bound Only):**

$$\hat{D}_{\text{KL}}^{\text{lower}}(P \parallel Q) \le D_{\text{KL}}(P \parallel Q)$$

  Because unobserved tail tokens can have arbitrarily small $Q(v)$, `KLD` is strictly reported as a log-sum lower bound rather than an unverified point estimate.

---

## 4. Interpreting Cross-Runtime Floors

In the [validation benchmark](../research/parity_results.md) on `Qwen/Qwen2.5-7B-Instruct`:

- **Intra-runtime replicate spread** across 5 identical runs was `0.000` on both `transformers` MPS and `llama.cpp` Metal.
- **Same-runtime quantization (`llama.cpp` FP16 → Q8_0)** measured `JSD ≈ 4.5e-5` nats with **100.0% containment** (`1,374 / 1,374` positions).
- **Cross-runtime conversion (`transformers` BF16 → `llama.cpp` FP16)** exhibited a non-zero kernel/conversion floor of `JSD ≈ 0.0040` nats.

To study quantization alone, compare with a higher-precision reference in the same engine. When changing engines, measure a matching control separately. The observed change is specific to this model and setup.
