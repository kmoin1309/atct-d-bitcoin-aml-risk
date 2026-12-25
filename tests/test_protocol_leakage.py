"""Comprehensive negative tests for evaluation protocol leakage guards."""

from __future__ import annotations

import networkx as nx
import pytest

from atct.protocol import (
    LeakageError,
    assert_fit_timestamps,
    assert_no_temporal_leakage,
    chronological_split,
)
from atct.types import GraphSnapshot


def _dummy_snapshots(n_timesteps: int = 10, nodes_per_time: int = 5) -> tuple[GraphSnapshot, ...]:
    snapshots = []
    for t in range(1, n_timesteps + 1):
        g = nx.DiGraph()
        for i in range(nodes_per_time):
            node_id = f"node_t{t}_{i}"
            g.add_node(node_id, timestep=t)
        for i in range(nodes_per_time - 1):
            g.add_edge(f"node_t{t}_{i}", f"node_t{t}_{i+1}")
        snapshots.append(GraphSnapshot(timestamp=t, graph=g, label=None))
    return tuple(snapshots)


def test_rejects_future_training_data():
    """Validator must raise LeakageError if training graph contains test-period node IDs."""
    snapshots = _dummy_snapshots(n_timesteps=10, nodes_per_time=4)
    split = chronological_split(snapshots, cutoff=5)

    # Deliberately contaminate training graph with a node from t=7
    leaky_training_graph = nx.compose_all([s.graph for s in split.train])
    leaky_training_graph.add_node("node_t7_0", timestep=7)

    with pytest.raises(LeakageError, match="training adjacency contains held-out nodes"):
        assert_no_temporal_leakage(split, training_graph=leaky_training_graph)


def test_rejects_future_labels():
    """Validator must raise LeakageError if training/fit timestamps include test-period timesteps."""
    cutoff = 34
    # Attempting to fit on timesteps that reach into the test period (e.g. 35, 40)
    leaky_timestamps = [10, 20, 30, 34, 35, 40]
    with pytest.raises(LeakageError, match="was fit with future timestep"):
        assert_fit_timestamps(leaky_timestamps, cutoff=cutoff, stage="TestClassifier")


def test_rejects_test_period_feature_selection():
    """Normalisation or feature screening seeing test nodes must be rejected."""
    snapshots = _dummy_snapshots(n_timesteps=10, nodes_per_time=4)
    split = chronological_split(snapshots, cutoff=5)

    # Leaky normalisation seen node from t=8
    leaky_seen_nodes = ["node_t1_0", "node_t2_1", "node_t8_0"]
    with pytest.raises(LeakageError, match="normalisation saw held-out nodes"):
        assert_no_temporal_leakage(split, normalisation_node_ids=leaky_seen_nodes)


def test_rejects_invalid_temporal_cutoff():
    """Cutoff outside valid temporal bounds must raise ValueError."""
    snapshots = _dummy_snapshots(n_timesteps=10, nodes_per_time=3)
    
    # Cutoff 0 leaves no training data
    with pytest.raises(ValueError, match="cutoff must leave non-empty"):
        chronological_split(snapshots, cutoff=0)

    # Cutoff 10 leaves no test data
    with pytest.raises(ValueError, match="cutoff must leave non-empty"):
        chronological_split(snapshots, cutoff=10)


def test_train_test_temporal_order():
    """Verify that train snapshots strictly precede test snapshots and node sets are disjoint."""
    snapshots = _dummy_snapshots(n_timesteps=10, nodes_per_time=4)
    split = chronological_split(snapshots, cutoff=6)

    max_train_t = max(s.timestamp for s in split.train)
    min_test_t = min(s.timestamp for s in split.test)
    assert max_train_t <= 6
    assert min_test_t > 6
    assert split.train_nodes.isdisjoint(split.test_nodes)
