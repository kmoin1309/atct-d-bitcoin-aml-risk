"""TDD tests for QRD 2027 exact 5-way SCC-centered reachability decomposition."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from atct.topology import (
    QRD_TOPOLOGY_FEATURE_NAMES,
    qrd_topology_features,
    scc_reachability_decomposition,
    scc_reachability_ratios,
)


def test_scc_reachability_partition_disjoint_and_complete_with_disconnected():
    """Core, IN, OUT, tendril, and disconnected must be pairwise disjoint and cover V."""
    g = nx.DiGraph()
    # Core cycle: 0 -> 1 -> 2 -> 0
    g.add_edges_from([(0, 1), (1, 2), (2, 0)])
    # IN feeder: 3 -> 0
    g.add_edge(3, 0)
    # OUT sink: 2 -> 4
    g.add_edge(2, 4)
    # Tendril in same weak basin: 3 -> 5 (cannot reach core, not reached from core)
    g.add_edge(3, 5)
    # Disconnected component: 6 -> 7, plus isolated node 8
    g.add_edge(6, 7)
    g.add_node(8)

    parts = scc_reachability_decomposition(g)
    sets = [parts["gscc"], parts["in"], parts["out"], parts["tendril"], parts["disconnected"]]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            assert not (sets[i] & sets[j]), f"Overlap between partition parts {i} and {j}"

    assert parts["gscc"] == {0, 1, 2}
    assert parts["in"] == {3}
    assert parts["out"] == {4}
    assert parts["tendril"] == {5}
    assert parts["disconnected"] == {6, 7, 8}

    ratios = scc_reachability_ratios(g)
    assert ratios.shape == (5,)
    assert np.isclose(ratios.sum(), 1.0)
    assert ratios == pytest.approx(np.array([3, 1, 1, 1, 3]) / 9.0)


def test_scc_reachability_ratios_dag_and_edgeless_graphs():
    """On a DAG (no cycle > 1 node), ratios must still be valid and sum to 1.0."""
    dag = nx.DiGraph([(0, 1), (1, 2), (3, 4)])
    ratios = scc_reachability_ratios(dag)
    assert ratios.shape == (5,)
    assert np.all(ratios >= 0.0)
    assert np.isclose(ratios.sum(), 1.0)
    # Largest SCC has size 1
    assert ratios[0] == pytest.approx(1.0 / 5.0)

    edgeless = nx.DiGraph()
    edgeless.add_nodes_from([0, 1, 2])
    ratios_edgeless = scc_reachability_ratios(edgeless)
    assert np.isclose(ratios_edgeless.sum(), 1.0)
    assert ratios_edgeless[4] == pytest.approx(1.0)  # all disconnected when no edges

    empty = nx.DiGraph()
    assert np.all(scc_reachability_ratios(empty) == 0.0)


def test_qrd_topology_features_shape_and_names():
    g = nx.DiGraph([(0, 1), (1, 0), (1, 2), (3, 4)])
    feats = qrd_topology_features(g)
    assert len(QRD_TOPOLOGY_FEATURE_NAMES) == 55
    assert QRD_TOPOLOGY_FEATURE_NAMES[:5] == (
        "gscc_ratio", "in_ratio", "out_ratio", "tendril_ratio", "disconnected_ratio",
    )
    assert feats.shape == (55,)
    assert np.isfinite(feats).all()
    assert np.isclose(feats[:5].sum(), 1.0)
