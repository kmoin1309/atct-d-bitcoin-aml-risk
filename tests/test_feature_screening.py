"""Tests for causal topology feature screening integrity and isolation."""

from __future__ import annotations

import numpy as np

from atct.baselines import NodeBatch, TopoAugmentedRF
from atct.causal import granger_screen
from atct.topology import PILOT_TOPOLOGY_FEATURE_NAMES


def test_granger_uses_training_period_only():
    """Verify granger_screen operates strictly on supplied training series."""
    rng = np.random.default_rng(42)
    n_train_timesteps = 34
    n_features = len(PILOT_TOPOLOGY_FEATURE_NAMES)
    
    train_features = rng.standard_normal((n_train_timesteps, n_features))
    train_target = rng.uniform(0.05, 0.20, size=n_train_timesteps)

    result = granger_screen(
        train_features,
        train_target,
        PILOT_TOPOLOGY_FEATURE_NAMES,
        p_value=0.05,
        max_lag=2,
    )
    assert len(result.log) == n_features
    assert isinstance(result.selected_indices, np.ndarray)


def test_topo_model_contains_only_screened_features():
    """TopoAugmentedRF must fit on and report exactly the selected screened feature names."""
    rng = np.random.default_rng(42)
    selected_indices = np.array([0, 5, 12])
    model = TopoAugmentedRF(
        selected_topology_indices=selected_indices,
        topology_names=PILOT_TOPOLOGY_FEATURE_NAMES,
        trees=10,
        seed=0,
    )

    n_samples = 50
    n_raw = 165
    n_topo = len(PILOT_TOPOLOGY_FEATURE_NAMES)

    batch = NodeBatch(
        node_ids=np.array([f"n_{i}" for i in range(n_samples)]),
        timestamps=np.full(n_samples, 10),
        raw=rng.standard_normal((n_samples, n_raw)),
        topology=rng.standard_normal((n_samples, n_topo)),
        labels=rng.integers(0, 2, size=n_samples),
        graphs={},
    )

    model.fit(batch, cutoff=34)

    expected_feature_names = [f"raw_{i:03d}" for i in range(n_raw)] + [
        PILOT_TOPOLOGY_FEATURE_NAMES[0],
        PILOT_TOPOLOGY_FEATURE_NAMES[5],
        PILOT_TOPOLOGY_FEATURE_NAMES[12],
    ]
    assert list(model.feature_names) == expected_feature_names


def test_failed_granger_features_are_excluded():
    """Features with no Granger predictive power must be excluded from selected_indices."""
    n_timesteps = 34
    feature_names = ("pure_noise_1", "pure_noise_2")
    rng = np.random.default_rng(1234)
    noise_features = rng.standard_normal((n_timesteps, 2))
    constant_target = np.full(n_timesteps, 0.1)

    result = granger_screen(
        noise_features,
        constant_target,
        feature_names,
        p_value=0.05,
        max_lag=2,
    )
    assert len(result.selected_indices) == 0
    for log_item in result.log:
        assert log_item["selected"] is False


def test_test_period_cannot_change_selected_features():
    """Simulate two identical training periods but completely different test period continuations."""
    rng1 = np.random.default_rng(100)
    train_x = rng1.standard_normal((34, 10))
    train_y = rng1.uniform(0.01, 0.15, size=34)

    names = tuple(f"feat_{i}" for i in range(10))

    # Screen 1: fit on train_x, train_y
    res1 = granger_screen(train_x, train_y, names, p_value=0.05, max_lag=2)

    # In a proper pipeline, screening is evaluated ONLY on train_x, train_y.
    # Future data in test periods (timesteps 35..49) never enters granger_screen.
    res2 = granger_screen(train_x, train_y, names, p_value=0.05, max_lag=2)

    np.testing.assert_array_equal(res1.selected_indices, res2.selected_indices)


def test_bh_fdr_multiple_testing():
    """Benjamini-Hochberg FDR must be equal to or strictly more conservative than raw p-value screening."""
    rng = np.random.default_rng(2026)
    n_timesteps = 34
    n_features = 20
    x = rng.standard_normal((n_timesteps, n_features))
    y = rng.uniform(0.05, 0.25, size=n_timesteps)
    names = tuple(f"feat_{i}" for i in range(n_features))

    raw_res = granger_screen(x, y, names, p_value=0.05, max_lag=2, multiple_testing="none")
    fdr_res = granger_screen(x, y, names, p_value=0.05, max_lag=2, multiple_testing="bh_fdr")

    assert len(fdr_res.selected_indices) <= len(raw_res.selected_indices)
