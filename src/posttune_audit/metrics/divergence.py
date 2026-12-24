"""Exact float64 two-sided JSD/TVD intervals and strict lower-bound KLD estimator.

Implements both partition regimes documented in docs/concepts/methodology.md:
1. Live Audit Mode (I = S_A, zero intersection loss).
2. Offline Snapshot-vs-Snapshot Mode (I = S_A ∩ S_B, common complement I^c = V \\ I).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from posttune_audit.core.schemas import StageLogprobs

LN2: float = math.log(2.0)
HALF_LN2: float = 0.5 * LN2


@dataclass(frozen=True, slots=True)
class PositionDivergence:
    """Per-target-position bounded divergence intervals and auxiliary diagnostics."""

    jsd_lower: np.ndarray  # float64[T]
    jsd_upper: np.ndarray  # float64[T]
    tvd_lower: np.ndarray  # float64[T]
    tvd_upper: np.ndarray  # float64[T]
    kld_lower: np.ndarray  # float64[T]
    top1_flipped: np.ndarray  # bool[T]
    p_comp_mass: np.ndarray  # float64[T]  P(I^c)
    q_comp_mass: np.ndarray  # float64[T]  Q(I^c)
    intersection_size: np.ndarray  # int32[T]


@dataclass(frozen=True, slots=True)
class DivergenceSummary:
    """Aggregate and per-position bounded divergence results."""

    mode: str  # "live" | "offline_intersection"
    num_prompts: int
    num_positions: int
    jsd_lower_mean: float
    jsd_upper_mean: float
    jsd_width_mean: float
    jsd_width_p95: float
    jsd_width_max: float
    tvd_lower_mean: float
    tvd_upper_mean: float
    kld_lower_mean: float
    kld_lower_p95: float
    kld_lower_max: float
    top1_flip_rate: float
    p_comp_mass_mean: float
    q_comp_mass_mean: float
    per_position: PositionDivergence


def _normalize_partition_probs(
    probs: np.ndarray,
    comp_mass: float | None = None,
) -> tuple[np.ndarray, float]:
    """Ensure {probs_I, comp_mass} lies strictly on the float64 probability simplex.

    When `comp_mass` is provided from direct complement summation (avoiding 1.0 - sum
    catastrophic cancellation), renormalizes the joint vector (probs_I, comp_mass) to sum
    to 1.0 without collapsing positive tail mass to zero.
    """
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    if comp_mass is not None:
        c = float(np.clip(comp_mass, 0.0, 1.0))
        total = float(np.sum(p, dtype=np.float64)) + c
        if total > 0.0:
            p = p / total
            c = c / total
        return p, c

    total = float(np.sum(p, dtype=np.float64))
    if total > 1.0:
        p = p / total
        comp = 0.0
    else:
        comp = float(max(0.0, 1.0 - total))
    return p, comp


def _kl_scalar(p: float, q: float) -> float:
    """Single-bin KL contribution p * ln(p / q) with 0 * ln(0/q) = 0."""
    if p <= 0.0:
        return 0.0
    if q <= 0.0:
        return math.inf
    return p * (math.log(p) - math.log(q))


def _jsd_scalar(p: float, q: float) -> float:
    """Single-bin JSD contribution 0.5 * (p ln(p/m) + q ln(q/m))."""
    m = 0.5 * (p + q)
    if m <= 0.0:
        return 0.0
    return 0.5 * (_kl_scalar(p, m) + _kl_scalar(q, m))


def _kl_vec(p: np.ndarray, q: np.ndarray) -> float:
    """Vectorized float64 partial KL sum over partition bins I."""
    if p.size == 0:
        return 0.0
    pos_p = p > 0.0
    if not np.any(pos_p):
        return 0.0
    p_nz = p[pos_p]
    q_nz = q[pos_p]
    if np.any(q_nz <= 0.0):
        return math.inf
    return float(np.sum(p_nz * (np.log(p_nz) - np.log(q_nz)), dtype=np.float64))


def _jsd_vec(p: np.ndarray, q: np.ndarray) -> float:
    """Vectorized float64 partial JSD sum over partition bins I."""
    if p.size == 0:
        return 0.0
    m = 0.5 * (p + q)
    term_p = np.zeros_like(p, dtype=np.float64)
    term_q = np.zeros_like(q, dtype=np.float64)
    mask_p = p > 0.0
    mask_q = q > 0.0
    term_p[mask_p] = p[mask_p] * (np.log(p[mask_p]) - np.log(m[mask_p]))
    term_q[mask_q] = q[mask_q] * (np.log(q[mask_q]) - np.log(m[mask_q]))
    return float(0.5 * np.sum(term_p + term_q, dtype=np.float64))


def _compute_position_bounds(
    p_i: np.ndarray,
    q_i: np.ndarray,
    p_comp_exact: float | None = None,
    q_comp_exact: float | None = None,
) -> tuple[float, float, float, float, float, float, float]:
    """Compute exact (jsd_lo, jsd_hi, tvd_lo, tvd_hi, kld_lo, p_c, q_c) on common partition I."""
    p_norm, p_c = _normalize_partition_probs(p_i, comp_mass=p_comp_exact)
    q_norm, q_c = _normalize_partition_probs(q_i, comp_mass=q_comp_exact)

    jsd_i = max(0.0, _jsd_vec(p_norm, q_norm))
    jsd_lo = max(0.0, jsd_i + _jsd_scalar(p_c, q_c))
    jsd_hi = min(LN2, max(jsd_lo, jsd_i + HALF_LN2 * (p_c + q_c)))

    tvd_i = float(0.5 * np.sum(np.abs(p_norm - q_norm), dtype=np.float64))
    tvd_lo = max(0.0, tvd_i + 0.5 * abs(p_c - q_c))
    tvd_hi = min(1.0, max(tvd_lo, tvd_i + 0.5 * (p_c + q_c)))

    kld_sum = _kl_vec(p_norm, q_norm) + _kl_scalar(p_c, q_c)
    kld_lo = max(0.0, kld_sum) if not math.isnan(kld_sum) else math.inf

    return jsd_lo, jsd_hi, tvd_lo, tvd_hi, kld_lo, p_c, q_c


def _summarize(
    mode: str,
    num_prompts: int,
    per_pos: PositionDivergence,
) -> DivergenceSummary:
    widths = per_pos.jsd_upper - per_pos.jsd_lower
    finite_kld = per_pos.kld_lower[np.isfinite(per_pos.kld_lower)]
    if finite_kld.size == per_pos.kld_lower.size:
        kld_mean = float(np.mean(per_pos.kld_lower))
        kld_p95 = float(np.percentile(per_pos.kld_lower, 95))
        kld_max = float(np.max(per_pos.kld_lower))
    else:
        kld_mean = math.inf
        kld_p95 = float(np.percentile(per_pos.kld_lower, 95))
        kld_max = math.inf

    return DivergenceSummary(
        mode=mode,
        num_prompts=num_prompts,
        num_positions=int(per_pos.jsd_lower.shape[0]),
        jsd_lower_mean=float(np.mean(per_pos.jsd_lower)),
        jsd_upper_mean=float(np.mean(per_pos.jsd_upper)),
        jsd_width_mean=float(np.mean(widths)),
        jsd_width_p95=float(np.percentile(widths, 95)),
        jsd_width_max=float(np.max(widths)),
        tvd_lower_mean=float(np.mean(per_pos.tvd_lower)),
        tvd_upper_mean=float(np.mean(per_pos.tvd_upper)),
        kld_lower_mean=kld_mean,
        kld_lower_p95=kld_p95,
        kld_lower_max=kld_max,
        top1_flip_rate=float(np.mean(per_pos.top1_flipped)),
        p_comp_mass_mean=float(np.mean(per_pos.p_comp_mass)),
        q_comp_mass_mean=float(np.mean(per_pos.q_comp_mass)),
        per_position=per_pos,
    )


def compare_live(ref_a: StageLogprobs, live_b_on_a: StageLogprobs) -> DivergenceSummary:
    """Compare Snapshot A against Stage B evaluated directly on S_A (Live Audit Mode)."""
    num_positions = int(ref_a.tail_masses.shape[0])
    if live_b_on_a.tail_masses.shape[0] != num_positions:
        raise ValueError("Snapshot position counts do not match.")
    if not np.array_equal(ref_a.prompt_offsets, live_b_on_a.prompt_offsets):
        raise ValueError("Snapshot prompt_offsets do not match.")
    if not np.array_equal(ref_a.pos_offsets, live_b_on_a.pos_offsets):
        raise ValueError("Live audit requires identical pos_offsets aligned to S_A.")
    if not np.array_equal(ref_a.token_ids, live_b_on_a.token_ids):
        raise ValueError("Live audit requires live_b_on_a token_ids to match ref_a exactly.")

    jsd_lo = np.empty(num_positions, dtype=np.float64)
    jsd_hi = np.empty(num_positions, dtype=np.float64)
    tvd_lo = np.empty(num_positions, dtype=np.float64)
    tvd_hi = np.empty(num_positions, dtype=np.float64)
    kld_lo = np.empty(num_positions, dtype=np.float64)
    flipped = np.empty(num_positions, dtype=bool)
    p_comp = np.empty(num_positions, dtype=np.float64)
    q_comp = np.empty(num_positions, dtype=np.float64)
    inter_sz = np.empty(num_positions, dtype=np.int32)

    offsets = ref_a.pos_offsets
    for i in range(num_positions):
        s, e = int(offsets[i]), int(offsets[i + 1])
        lp_a = ref_a.logprobs[s:e].astype(np.float64)
        lp_b = live_b_on_a.logprobs[s:e].astype(np.float64)
        p_i = np.exp(lp_a)
        q_i = np.exp(lp_b)
        p_tail = float(ref_a.tail_masses[i])
        q_tail = float(live_b_on_a.tail_masses[i])

        j_l, j_u, t_l, t_u, k_l, pc, qc = _compute_position_bounds(
            p_i, q_i, p_comp_exact=p_tail, q_comp_exact=q_tail
        )
        jsd_lo[i], jsd_hi[i] = j_l, j_u
        tvd_lo[i], tvd_hi[i] = t_l, t_u
        kld_lo[i] = k_l
        p_comp[i], q_comp[i] = pc, qc
        inter_sz[i] = e - s

        # Top-1 flip check: argmax over S_A, or tail mass exceeding argmax probability in B.
        top_a_idx = int(np.argmax(lp_a))
        top_b_idx = int(np.argmax(lp_b))
        top_b_prob = float(q_i[top_b_idx])
        flipped[i] = (top_a_idx != top_b_idx) or (qc > top_b_prob)

    per_pos = PositionDivergence(
        jsd_lower=jsd_lo,
        jsd_upper=jsd_hi,
        tvd_lower=tvd_lo,
        tvd_upper=tvd_hi,
        kld_lower=kld_lo,
        top1_flipped=flipped,
        p_comp_mass=p_comp,
        q_comp_mass=q_comp,
        intersection_size=inter_sz,
    )
    return _summarize("live", int(ref_a.prompt_offsets.shape[0] - 1), per_pos)


def compare_snapshots(snap_a: StageLogprobs, snap_b: StageLogprobs) -> DivergenceSummary:
    """Compare two pre-saved snapshots on their exact per-position intersection I = S_A ∩ S_B."""
    num_positions = int(snap_a.tail_masses.shape[0])
    if snap_b.tail_masses.shape[0] != num_positions:
        raise ValueError("Snapshot position counts do not match.")
    if not np.array_equal(snap_a.prompt_offsets, snap_b.prompt_offsets):
        raise ValueError("Snapshot prompt_offsets do not match.")

    jsd_lo = np.empty(num_positions, dtype=np.float64)
    jsd_hi = np.empty(num_positions, dtype=np.float64)
    tvd_lo = np.empty(num_positions, dtype=np.float64)
    tvd_hi = np.empty(num_positions, dtype=np.float64)
    kld_lo = np.empty(num_positions, dtype=np.float64)
    flipped = np.empty(num_positions, dtype=bool)
    p_comp = np.empty(num_positions, dtype=np.float64)
    q_comp = np.empty(num_positions, dtype=np.float64)
    inter_sz = np.empty(num_positions, dtype=np.int32)

    off_a = snap_a.pos_offsets
    off_b = snap_b.pos_offsets
    for i in range(num_positions):
        sa, ea = int(off_a[i]), int(off_a[i + 1])
        sb, eb = int(off_b[i]), int(off_b[i + 1])

        ids_a = snap_a.token_ids[sa:ea]
        lp_a = snap_a.logprobs[sa:ea].astype(np.float64)
        ids_b = snap_b.token_ids[sb:eb]
        lp_b = snap_b.logprobs[sb:eb].astype(np.float64)

        # Common intersection I = S_A ∩ S_B; compute exact complement masses by summing
        # positive excluded terms + stored tail_masses (zero catastrophic cancellation).
        common_ids, idx_a, idx_b = np.intersect1d(
            ids_a, ids_b, assume_unique=True, return_indices=True
        )
        p_all = np.exp(lp_a)
        q_all = np.exp(lp_b)
        if common_ids.size > 0:
            p_i = p_all[idx_a]
            q_i = q_all[idx_b]
            mask_a = np.ones(ids_a.size, dtype=bool)
            mask_a[idx_a] = False
            mask_b = np.ones(ids_b.size, dtype=bool)
            mask_b[idx_b] = False
            p_comp_exact = float(np.sum(p_all[mask_a], dtype=np.float64)) + float(
                snap_a.tail_masses[i]
            )
            q_comp_exact = float(np.sum(q_all[mask_b], dtype=np.float64)) + float(
                snap_b.tail_masses[i]
            )
        else:
            p_i = np.empty(0, dtype=np.float64)
            q_i = np.empty(0, dtype=np.float64)
            p_comp_exact = float(np.sum(p_all, dtype=np.float64)) + float(snap_a.tail_masses[i])
            q_comp_exact = float(np.sum(q_all, dtype=np.float64)) + float(snap_b.tail_masses[i])

        j_l, j_u, t_l, t_u, k_l, pc, qc = _compute_position_bounds(
            p_i, q_i, p_comp_exact=p_comp_exact, q_comp_exact=q_comp_exact
        )
        jsd_lo[i], jsd_hi[i] = j_l, j_u
        tvd_lo[i], tvd_hi[i] = t_l, t_u
        kld_lo[i] = k_l
        p_comp[i], q_comp[i] = pc, qc
        inter_sz[i] = int(common_ids.size)

        top_id_a = int(ids_a[int(np.argmax(lp_a))])
        top_id_b = int(ids_b[int(np.argmax(lp_b))])
        flipped[i] = top_id_a != top_id_b

    per_pos = PositionDivergence(
        jsd_lower=jsd_lo,
        jsd_upper=jsd_hi,
        tvd_lower=tvd_lo,
        tvd_upper=tvd_hi,
        kld_lower=kld_lo,
        top1_flipped=flipped,
        p_comp_mass=p_comp,
        q_comp_mass=q_comp,
        intersection_size=inter_sz,
    )
    return _summarize("offline_intersection", int(snap_a.prompt_offsets.shape[0] - 1), per_pos)


def compute_full_vocab_reference(
    logprobs_p: np.ndarray,
    logprobs_q: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute exact full-vocabulary JSD, TVD, and D_KL(P || Q) in float64.

    Accepts 2D arrays of shape [num_positions, vocab_size] containing natural log-probabilities.
    """
    lp_p = np.asarray(logprobs_p, dtype=np.float64)
    lp_q = np.asarray(logprobs_q, dtype=np.float64)
    if lp_p.ndim != 2 or lp_p.shape != lp_q.shape:
        raise ValueError(f"Expected matching 2D arrays, got {lp_p.shape} vs {lp_q.shape}.")

    num_pos = lp_p.shape[0]
    jsd = np.empty(num_pos, dtype=np.float64)
    tvd = np.empty(num_pos, dtype=np.float64)
    kld = np.empty(num_pos, dtype=np.float64)

    for i in range(num_pos):
        p = np.exp(lp_p[i])
        q = np.exp(lp_q[i])
        p_sum = float(np.sum(p, dtype=np.float64))
        q_sum = float(np.sum(q, dtype=np.float64))
        if p_sum > 0.0:
            p = p / p_sum
        if q_sum > 0.0:
            q = q / q_sum

        jsd[i] = max(0.0, _jsd_vec(p, q))
        tvd[i] = float(0.5 * np.sum(np.abs(p - q), dtype=np.float64))
        kld[i] = max(0.0, _kl_vec(p, q))

    return {"jsd": jsd, "tvd": tvd, "kld": kld}
