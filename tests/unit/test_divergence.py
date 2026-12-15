"""Analytical and randomized tests for bounded JSD/TVD intervals and KLD lower bounds."""

from __future__ import annotations

import math

import numpy as np
import pytest

from posttune_audit.core.schemas import StageLogprobs
from posttune_audit.core.snapshot import (
    _stable_log_softmax,
    candidate_ids_from_snapshot,
    extract_at_candidate_ids,
    pack_adaptive_top_k,
)
from posttune_audit.metrics.divergence import (
    LN2,
    compare_live,
    compare_snapshots,
    compute_full_vocab_reference,
)


def _single_pos_snapshot(ids: list[int], probs: list[float]) -> StageLogprobs:
    p = np.asarray(probs, dtype=np.float64)
    tail = float(np.clip(1.0 - np.sum(p), 0.0, 1.0))
    return StageLogprobs(
        token_ids=np.asarray(ids, dtype=np.int32),
        logprobs=np.log(p).astype(np.float32),
        pos_offsets=np.asarray([0, len(ids)], dtype=np.int32),
        prompt_offsets=np.asarray([0, 1], dtype=np.int32),
        tail_masses=np.asarray([tail], dtype=np.float32),
        elapsed_sec=0.0,
    )


def test_identical_distributions_have_zero_lower_bound() -> None:
    snap = _single_pos_snapshot([0, 1, 2], [0.5, 0.3, 0.2])
    res_live = compare_live(snap, snap)
    res_off = compare_snapshots(snap, snap)

    for res in (res_live, res_off):
        assert res.jsd_lower_mean == pytest.approx(0.0, abs=1e-12)
        assert res.jsd_upper_mean == pytest.approx(0.0, abs=1e-6)
        assert res.tvd_lower_mean == pytest.approx(0.0, abs=1e-12)
        assert res.kld_lower_mean == pytest.approx(0.0, abs=1e-12)
        assert res.top1_flip_rate == 0.0


def test_disjoint_supports_match_closed_form_extremes() -> None:
    snap_a = _single_pos_snapshot([0, 1], [0.6, 0.4])
    snap_b = _single_pos_snapshot([2, 3], [0.7, 0.3])

    res = compare_snapshots(snap_a, snap_b)
    # Intersection is empty: P(I^c) = 1.0, Q(I^c) = 1.0 -> lumped lower = 0, upper = ln(2) / 1.0
    assert res.per_position.intersection_size[0] == 0
    assert res.jsd_lower_mean == pytest.approx(0.0, abs=1e-12)
    assert res.jsd_upper_mean == pytest.approx(LN2, abs=1e-6)
    assert res.tvd_lower_mean == pytest.approx(0.0, abs=1e-12)
    assert res.tvd_upper_mean == pytest.approx(1.0, abs=1e-6)
    assert res.top1_flip_rate == 1.0


def test_known_two_point_analytical_values() -> None:
    # P = (0.75, 0.25), Q = (0.25, 0.75) -> exact support stored, zero tail
    snap_a = _single_pos_snapshot([10, 20], [0.75, 0.25])
    snap_b = _single_pos_snapshot([10, 20], [0.25, 0.75])

    expected_tvd = 0.5
    expected_kld = 0.75 * math.log(3.0) + 0.25 * math.log(1.0 / 3.0)
    expected_jsd = 0.5 * (
        0.75 * math.log(0.75 / 0.5)
        + 0.25 * math.log(0.25 / 0.5)
        + 0.25 * math.log(0.25 / 0.5)
        + 0.75 * math.log(0.75 / 0.5)
    )

    res = compare_live(snap_a, snap_b)
    assert res.jsd_lower_mean == pytest.approx(expected_jsd, rel=1e-6)
    assert res.jsd_upper_mean == pytest.approx(expected_jsd, rel=1e-6)
    assert res.tvd_lower_mean == pytest.approx(expected_tvd, rel=1e-6)
    assert res.tvd_upper_mean == pytest.approx(expected_tvd, rel=1e-6)
    assert res.kld_lower_mean == pytest.approx(expected_kld, rel=1e-6)
    assert res.top1_flip_rate == 1.0


@pytest.mark.parametrize("drift_scale", [0.05, 0.4, 2.0])
def test_monte_carlo_containment_live_and_offline(drift_scale: float) -> None:
    """Verify exact two-sided JSD/TVD containment and KLD lower-bound soundness across regimes."""
    rng = np.random.default_rng(int(drift_scale * 1000) + 17)
    num_positions = 150
    vocab_size = 1024

    # Mix sharp, medium, and heavy-tail logit scales
    scales = rng.choice([0.5, 1.5, 3.0, 5.0], size=(num_positions, 1))
    logits_p = (rng.normal(0.0, 1.0, size=(num_positions, vocab_size)) * scales).astype(np.float32)
    logits_q = (logits_p + rng.normal(0.0, drift_scale, size=(num_positions, vocab_size))).astype(
        np.float32
    )

    lp_p_full = np.stack([_stable_log_softmax(logits_p[i]) for i in range(num_positions)], axis=0)
    lp_q_full = np.stack([_stable_log_softmax(logits_q[i]) for i in range(num_positions)], axis=0)
    truth = compute_full_vocab_reference(lp_p_full, lp_q_full)

    snap_p = pack_adaptive_top_k([logits_p], mass_threshold=0.999, k_max=256)
    snap_q = pack_adaptive_top_k([logits_q], mass_threshold=0.999, k_max=256)
    live_q = extract_at_candidate_ids([logits_q], candidate_ids_from_snapshot(snap_p))

    tol = 1e-5  # float32 storage quantization tolerance
    for mode_res in (compare_live(snap_p, live_q), compare_snapshots(snap_p, snap_q)):
        pp = mode_res.per_position
        assert np.all(pp.jsd_lower <= truth["jsd"] + tol)
        assert np.all(truth["jsd"] <= pp.jsd_upper + tol)
        assert np.all(pp.tvd_lower <= truth["tvd"] + tol)
        assert np.all(truth["tvd"] <= pp.tvd_upper + tol)
        assert np.all(pp.kld_lower <= truth["kld"] + tol)


def test_live_mode_worst_case_width_at_999_mass() -> None:
    """When both P(I^c) and Q(I^c) <= 0.001, JSD bound width must stay <= 6.94e-4 nats."""
    rng = np.random.default_rng(99)
    logits_p = rng.normal(0.0, 5.5, size=(40, 2000)).astype(np.float32)
    logits_q = (logits_p + rng.normal(0.0, 0.05, size=(40, 2000))).astype(np.float32)

    snap_p = pack_adaptive_top_k([logits_p], mass_threshold=0.999, k_max=512)
    live_q = extract_at_candidate_ids([logits_q], candidate_ids_from_snapshot(snap_p))
    res = compare_live(snap_p, live_q)

    pp = res.per_position
    widths = pp.jsd_upper - pp.jsd_lower
    # Closed-form worst-case upper bound on width holds at every position:
    assert np.all(widths <= (0.5 * LN2) * (pp.p_comp_mass + pp.q_comp_mass) + 1e-12)

    low_tail_mask = (pp.p_comp_mass <= 0.001) & (pp.q_comp_mass <= 0.001)
    assert int(np.sum(low_tail_mask)) >= 20
    assert float(np.max(widths[low_tail_mask])) <= 6.94e-4


def test_ultra_peaked_softmax_avoids_float32_tail_cancellation_kld_inf() -> None:
    """Regression test: ultra-peaked logits must keep finite KLD lower bound <= KLD true."""
    # Two dominant tokens with tiny ~1e-9 residual mass across 1000 tail tokens.
    logits_p = np.full((1, 1000), -25.0, dtype=np.float32)
    logits_p[0, 0] = 0.0
    logits_p[0, 1] = -4.0

    logits_q = np.full((1, 1000), -26.0, dtype=np.float32)
    logits_q[0, 0] = 0.0
    logits_q[0, 1] = -0.36

    lp_p = _stable_log_softmax(logits_p[0])[None, :]
    lp_q = _stable_log_softmax(logits_q[0])[None, :]
    truth = compute_full_vocab_reference(lp_p, lp_q)

    snap_p = pack_adaptive_top_k([logits_p], mass_threshold=0.999, k_max=512)
    snap_q = pack_adaptive_top_k([logits_q], mass_threshold=0.999, k_max=512)
    live_q = extract_at_candidate_ids([logits_q], candidate_ids_from_snapshot(snap_p))

    for res in (compare_live(snap_p, live_q), compare_snapshots(snap_p, snap_q)):
        assert math.isfinite(res.kld_lower_mean)
        assert res.per_position.q_comp_mass[0] > 0.0
        assert res.per_position.kld_lower[0] <= truth["kld"][0] + 1e-6
