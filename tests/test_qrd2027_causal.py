"""TDD tests for QRD 2027 pre-registered single-rule Granger screening."""

from __future__ import annotations

import numpy as np
import pytest
from statsmodels.stats.multitest import multipletests

from atct.causal import granger_screen_strict


def test_granger_screen_strict_single_rule_fixed_lag_and_bh_exact():
    """Pre-registered rule: ADF gates transform once, fixed lag=2, exact BH q-values."""
    rng = np.random.default_rng(1234)
    t = 40
    # Stationary driver -> target at lag 2
    x0 = rng.normal(0.0, 1.0, size=t)
    y = np.zeros(t)
    y[2:] = 0.85 * x0[:-2] + rng.normal(0.0, 0.15, size=t - 2)

    # Non-stationary random walk noise (should be first-differenced by ADF)
    x1 = np.cumsum(rng.normal(0.0, 1.0, size=t))
    # Pure stationary noise
    x2 = rng.normal(0.0, 1.0, size=t)
    # Constant degenerate feature (should yield NaN / p=1.0 gracefully, not crash)
    x3 = np.ones(t)

    feats = np.column_stack([x0, x1, x2, x3])
    names = ("driver_lag2", "rw_noise", "stat_noise", "constant")

    res = granger_screen_strict(feats, y, names, lag=2, alpha=0.05, adf_alpha=0.05)

    assert len(res.log) == 4
    # Driver at lag 2 should be selected under both unadjusted and BH-FDR
    by_name = {row["feature"]: row for row in res.log}
    assert by_name["driver_lag2"]["lag"] == 2
    assert by_name["driver_lag2"]["selected_unadjusted"] is True
    assert by_name["driver_lag2"]["selected_bh"] is True
    assert np.isfinite(by_name["driver_lag2"]["f_stat"])
    assert by_name["rw_noise"]["transform"] == "diff"
    assert by_name["constant"]["selected_unadjusted"] is False
    assert by_name["constant"]["selected_bh"] is False

    # Verify BH q-values match statsmodels multipletests on the exact vector of 4 single p-values
    raw_p = np.array([row["p_value"] for row in res.log], dtype=float)
    reject_expected, q_expected, _, _ = multipletests(raw_p, alpha=0.05, method="fdr_bh")
    for row, rej, q in zip(res.log, reject_expected, q_expected):
        assert row["q_value"] == pytest.approx(float(q), abs=1e-10)
        assert row["selected_bh"] is bool(rej)

    # Selected indices must match selected_bh indices
    expected_bh_idx = np.where(reject_expected)[0]
    assert np.array_equal(res.selected_indices, expected_bh_idx)


def test_granger_screen_strict_does_not_hunt_other_lags():
    """A signal exclusively at lag 1 when testing fixed lag=3 must use lag=3 only."""
    rng = np.random.default_rng(7)
    t = 34
    x = rng.normal(0.0, 1.0, size=(t, 2))
    y = rng.normal(0.0, 1.0, size=t)
    res = granger_screen_strict(x, y, ("a", "b"), lag=3, alpha=0.05)
    assert all(row["lag"] == 3 for row in res.log)
    assert all("transform" in row and "f_stat" in row and "q_value" in row for row in res.log)
