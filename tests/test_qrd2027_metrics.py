"""TDD tests for QRD 2027 operational risk metrics, calibration, and statistical tests."""

from __future__ import annotations

import numpy as np
import pytest

from atct.metrics import (
    binary_risk_metrics,
    calibration_curve_bins,
    moving_block_bootstrap_ci,
    paired_permutation_test,
    per_timestep_risk_metrics,
    tost_equivalence,
)


def test_binary_risk_metrics_computes_ranking_capacity_and_calibration():
    y_true = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0] * 10, dtype=int)  # 20% prevalence, n=100
    # Perfect ranking: positives at top
    y_prob = np.linspace(0.99, 0.01, 100)
    y_true = np.zeros(100, dtype=int)
    y_true[:10] = 1  # 10 positives in top 10

    m = binary_risk_metrics(y_true, y_prob, threshold=0.5, capacities=(0.05, 0.10, 0.20))
    assert m["ap"] == pytest.approx(1.0, abs=1e-6)
    assert m["roc_auc"] == pytest.approx(1.0, abs=1e-6)
    assert m["recall_at_5pct"] == pytest.approx(0.5, abs=1e-6)  # top 5 captures 5/10 positives
    assert m["precision_at_5pct"] == pytest.approx(1.0, abs=1e-6)
    assert m["recall_at_10pct"] == pytest.approx(1.0, abs=1e-6)
    assert m["precision_at_10pct"] == pytest.approx(1.0, abs=1e-6)
    assert m["recall_at_20pct"] == pytest.approx(1.0, abs=1e-6)
    assert m["precision_at_20pct"] == pytest.approx(0.5, abs=1e-6)
    assert 0.0 <= m["brier"] <= 1.0
    assert 0.0 <= m["ece"] <= 1.0


def test_per_timestep_risk_metrics_handles_zero_positive_window():
    timestamps = np.array([35] * 20 + [36] * 20)
    y_true = np.array([1, 1] + [0] * 18 + [0] * 20)
    y_prob = np.linspace(0.9, 0.1, 40)

    rows = per_timestep_risk_metrics(timestamps, y_true, y_prob, threshold=0.5, capacities=(0.05, 0.10))
    assert len(rows) == 2
    assert rows[0]["timestep"] == 35
    assert rows[0]["n_illicit"] == 2
    assert rows[0]["ap"] == pytest.approx(1.0, abs=1e-6)
    assert rows[1]["timestep"] == 36
    assert rows[1]["n_illicit"] == 0
    assert np.isnan(rows[1]["roc_auc"])
    assert np.isfinite(rows[1]["brier"])


def test_moving_block_bootstrap_permutation_tost_and_calibration():
    vals = np.array([0.80, 0.82, 0.78, 0.85, 0.79, 0.81, 0.84, 0.77, 0.83, 0.80])
    mean, lo, hi = moving_block_bootstrap_ci(vals, block_size=3, seed=0, draws=1000)
    assert lo <= mean <= hi

    a = np.array([0.82, 0.83, 0.81, 0.84, 0.82, 0.83])
    b = np.array([0.70, 0.71, 0.69, 0.72, 0.70, 0.71])
    p_perm = paired_permutation_test(a, b, seed=0)
    assert p_perm < 0.05

    near_zero = np.array([-0.0004, 0.0002, -0.0005, 0.0001, -0.0002, 0.0000, -0.0003, 0.0001, -0.0001, -0.0003])
    tost = tost_equivalence(near_zero, margin=0.005)
    assert tost["equivalent"] is True
    assert tost["p_tost"] < 0.05

    y_true = np.array([0, 0, 0, 1, 1, 1, 0, 1, 0, 1])
    y_prob = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.8, 0.2, 0.9, 0.1, 0.85])
    bins = calibration_curve_bins(y_true, y_prob, n_bins=5)
    assert sum(b["count"] for b in bins) == len(y_true)
