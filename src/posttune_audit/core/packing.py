"""Log-softmax math and adaptive top-k CSR packing for teacher-forced logits."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from posttune_audit.core.schemas import StageLogprobs


def stable_log_softmax(logits_1d: np.ndarray) -> np.ndarray:
    """Compute numerically stable natural log-softmax in float64."""
    x = np.asarray(logits_1d, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("logits_1d must be a non-empty 1D array.")
    max_val = float(np.max(x))
    shifted = x - max_val
    lse = max_val + float(np.log(np.sum(np.exp(shifted))))
    return x - lse


def pack_adaptive_top_k(
    logits_per_prompt: Sequence[np.ndarray],
    mass_threshold: float = 0.999,
    k_max: int = 512,
    elapsed_sec: float = 0.0,
) -> StageLogprobs:
    """Pack per-prompt target logits [T_i, V] into CSR adaptive top-k StageLogprobs.

    At each position t, retains the smallest top-k_t subset covering >= mass_threshold
    probability mass (clamped to 1 <= k_t <= min(k_max, V)) with exact float64-summed
    residual tail mass.
    """
    if not logits_per_prompt:
        raise ValueError("logits_per_prompt must be non-empty.")
    if not (0.0 < mass_threshold <= 1.0):
        raise ValueError("mass_threshold must lie in (0.0, 1.0].")
    if k_max < 1 or k_max > 512:
        raise ValueError("k_max must lie in [1, 512].")

    token_id_chunks: list[np.ndarray] = []
    logprob_chunks: list[np.ndarray] = []
    pos_offsets: list[int] = [0]
    prompt_offsets: list[int] = [0]
    tail_masses: list[float] = []

    running_entries = 0
    running_positions = 0

    for prompt_logits in logits_per_prompt:
        arr = np.asarray(prompt_logits)
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
            raise ValueError(f"Expected 2D logits [T_i, V], got shape {arr.shape}.")
        num_pos, vocab_size = arr.shape
        limit = min(k_max, vocab_size)

        for pos_idx in range(num_pos):
            lp64 = stable_log_softmax(arr[pos_idx])
            if limit < vocab_size:
                part_idx = np.argpartition(-lp64, limit - 1)[:limit]
            else:
                part_idx = np.arange(vocab_size, dtype=np.int64)

            # Deterministic sort: descending logprob, ascending token_id on ties.
            order = np.lexsort((part_idx, -lp64[part_idx]))
            top_ids = part_idx[order]
            top_lp64 = lp64[top_ids]

            probs = np.exp(top_lp64)
            cumsum = np.cumsum(probs, dtype=np.float64)
            hit = np.flatnonzero(cumsum >= mass_threshold)
            k_t = int(hit[0]) + 1 if hit.size > 0 else limit
            k_t = max(1, min(k_t, limit))

            kept_ids = top_ids[:k_t].astype(np.int32)
            kept_lp32 = top_lp64[:k_t].astype(np.float32)
            # Compute exact complement mass directly from excluded vocabulary tokens in float64
            # to avoid catastrophic cancellation (1.0 - sum_kept == 0.0) on ultra-peaked logits.
            if k_t < vocab_size:
                comp_mask = np.ones(vocab_size, dtype=bool)
                comp_mask[kept_ids] = False
                tail = float(np.clip(np.sum(np.exp(lp64[comp_mask]), dtype=np.float64), 0.0, 1.0))
            else:
                tail = 0.0

            token_id_chunks.append(kept_ids)
            logprob_chunks.append(kept_lp32)
            tail_masses.append(tail)

            running_entries += k_t
            pos_offsets.append(running_entries)

        running_positions += num_pos
        prompt_offsets.append(running_positions)

    return StageLogprobs(
        token_ids=np.concatenate(token_id_chunks),
        logprobs=np.concatenate(logprob_chunks),
        pos_offsets=np.asarray(pos_offsets, dtype=np.int32),
        prompt_offsets=np.asarray(prompt_offsets, dtype=np.int32),
        tail_masses=np.asarray(tail_masses, dtype=np.float32),
        elapsed_sec=float(elapsed_sec),
    )


def extract_at_candidate_ids(
    logits_per_prompt: Sequence[np.ndarray],
    candidate_ids_per_pos: Sequence[np.ndarray],
    elapsed_sec: float = 0.0,
) -> StageLogprobs:
    """Evaluate exact float32 logprobs at pre-specified candidate token IDs (Live Audit Mode)."""
    if not logits_per_prompt:
        raise ValueError("logits_per_prompt must be non-empty.")

    total_pos = sum(int(np.asarray(x).shape[0]) for x in logits_per_prompt)
    if len(candidate_ids_per_pos) != total_pos:
        raise ValueError(
            f"candidate_ids_per_pos length ({len(candidate_ids_per_pos)}) "
            f"!= total positions ({total_pos})."
        )

    token_id_chunks: list[np.ndarray] = []
    logprob_chunks: list[np.ndarray] = []
    pos_offsets: list[int] = [0]
    prompt_offsets: list[int] = [0]
    tail_masses: list[float] = []

    running_entries = 0
    global_pos = 0

    for prompt_logits in logits_per_prompt:
        arr = np.asarray(prompt_logits)
        if arr.ndim != 2 or arr.shape[0] < 1:
            raise ValueError(f"Expected 2D logits [T_i, V], got shape {arr.shape}.")
        num_pos, vocab_size = arr.shape

        for pos_idx in range(num_pos):
            cand_ids = np.asarray(candidate_ids_per_pos[global_pos], dtype=np.int32)
            if cand_ids.ndim != 1 or cand_ids.size < 1:
                raise ValueError(f"Position {global_pos} has empty candidate_ids.")
            if int(np.min(cand_ids)) < 0 or int(np.max(cand_ids)) >= vocab_size:
                raise ValueError(
                    f"Candidate token ID out of vocab bounds [0, {vocab_size}) at pos {global_pos}."
                )

            lp64 = stable_log_softmax(arr[pos_idx])
            sel_lp32 = lp64[cand_ids].astype(np.float32)
            # Sum complement directly in float64 to avoid 1.0 - sum cancellation near 1.0.
            if cand_ids.size < vocab_size:
                comp_mask = np.ones(vocab_size, dtype=bool)
                comp_mask[cand_ids] = False
                q_tail = float(np.clip(np.sum(np.exp(lp64[comp_mask]), dtype=np.float64), 0.0, 1.0))
            else:
                q_tail = 0.0

            token_id_chunks.append(cand_ids)
            logprob_chunks.append(sel_lp32)
            tail_masses.append(q_tail)

            running_entries += int(cand_ids.size)
            pos_offsets.append(running_entries)
            global_pos += 1

        prompt_offsets.append(global_pos)

    return StageLogprobs(
        token_ids=np.concatenate(token_id_chunks),
        logprobs=np.concatenate(logprob_chunks),
        pos_offsets=np.asarray(pos_offsets, dtype=np.int32),
        prompt_offsets=np.asarray(prompt_offsets, dtype=np.int32),
        tail_masses=np.asarray(tail_masses, dtype=np.float32),
        elapsed_sec=float(elapsed_sec),
    )


def candidate_ids_from_snapshot(snapshot: StageLogprobs) -> list[np.ndarray]:
    """Extract per-position candidate token_id arrays from a reference StageLogprobs."""
    offsets = snapshot.pos_offsets
    return [
        snapshot.token_ids[int(offsets[i]) : int(offsets[i + 1])]
        for i in range(offsets.shape[0] - 1)
    ]
