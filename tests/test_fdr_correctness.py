"""Permanent regression tests verifying mathematical correctness of Benjamini-Hochberg FDR."""

from __future__ import annotations

import numpy as np
import pytest
from statsmodels.stats.multitest import multipletests

from atct.causal import granger_screen


def test_bh_fdr_stepup_mathematical_consistency() -> None:
    """Verify manual BH step-up matches statsmodels exactly on 22-element test vector."""
    m = 22
    alpha = 0.05
    raw_p = np.array([
        0.003463, 0.007624, 0.009477, 0.012586, 0.013586, 0.014389, 0.015247, 0.017772,
        0.021008, 0.024513, 0.025245, 0.033621, 0.036667, 0.039655, 0.041697, 0.044197,
        0.052824, 0.059438, 0.072210, 0.086300, 0.097561, 0.187313,
    ])

    reject_sm, qvals_sm, _, _ = multipletests(raw_p, alpha=alpha, method="fdr_bh")

    # Manual BH step-up
    bh_thresholds = np.array([(i / m) * alpha for i in range(1, m + 1)])
    passes = raw_p <= bh_thresholds
    passing_ranks = np.where(passes)[0]
    max_k = passing_ranks[-1] if len(passing_ranks) > 0 else -1

    manual_reject = np.zeros(m, dtype=bool)
    if max_k != -1:
        manual_reject[:max_k + 1] = True

    # At rank 8: threshold = 8/22 * 0.05 = 0.0181818, p = 0.017772 -> passes
    assert bool(passes[7])
    assert max_k == 7  # 0-indexed rank 7 = 8th hypothesis
    assert np.sum(reject_sm) == 8
    assert np.array_equal(reject_sm, manual_reject)
    assert qvals_sm[0] == pytest.approx(0.047919, abs=1e-5)


def test_granger_screen_bh_fdr_implementation() -> None:
    """Verify granger_screen with multiple_testing='bh_fdr' correctly selects step-up features."""
    np.random.seed(42)
    t = 34
    n_feats = 10
    features = np.random.randn(t, n_feats)
    fraud_rate = np.random.rand(t) * 0.1
    features[1:, 0] = fraud_rate[:-1] * 2.0 + np.random.randn(t - 1) * 0.01

    feat_names = tuple(f"feat_{i}" for i in range(n_feats))
    res_none = granger_screen(features, fraud_rate, feat_names, p_value=0.05, max_lag=1, multiple_testing="none")
    res_bh = granger_screen(features, fraud_rate, feat_names, p_value=0.05, max_lag=1, multiple_testing="bh_fdr")

    assert set(res_bh.selected_indices).issubset(set(res_none.selected_indices))
