"""Integrity tests for graph ablation controls (real, edge_shuffle, edge_removed)."""

from __future__ import annotations

import networkx as nx

from atct.rewiring import apply_ablation, edge_removed, edge_shuffle


def _sample_graph() -> nx.DiGraph:
    g = nx.DiGraph()
    for i in range(10):
        g.add_node(f"tx_{i}", timestep=1, raw_feature_0=float(i * 1.5))
    g.add_edge("tx_0", "tx_1")
    g.add_edge("tx_1", "tx_2")
    g.add_edge("tx_2", "tx_3")
    g.add_edge("tx_3", "tx_4")
    g.add_edge("tx_4", "tx_0")
    g.add_edge("tx_5", "tx_6")
    g.add_edge("tx_7", "tx_8")
    return g


def test_node_features_and_labels_preserved_under_shuffle():
    """Edge shuffling must preserve all node identities, node counts, and attributes."""
    g = _sample_graph()
    shuffled = edge_shuffle(g, seed=42)

    assert set(shuffled.nodes) == set(g.nodes)
    assert shuffled.number_of_nodes() == g.number_of_nodes()
    for node in g.nodes:
        assert shuffled.nodes[node] == g.nodes[node]


def test_node_features_and_labels_preserved_under_removal():
    """Edge removal must preserve all node identities and attributes with zero edges."""
    g = _sample_graph()
    removed = edge_removed(g)

    assert set(removed.nodes) == set(g.nodes)
    assert removed.number_of_nodes() == g.number_of_nodes()
    assert removed.number_of_edges() == 0
    for node in g.nodes:
        assert removed.nodes[node] == g.nodes[node]


def test_edge_shuffle_deterministic_under_seed():
    """Edge shuffling must produce identical adjacency under the same seed and different under another."""
    g = _sample_graph()
    shuffled_1 = edge_shuffle(g, seed=123)
    shuffled_2 = edge_shuffle(g, seed=123)
    shuffled_3 = edge_shuffle(g, seed=999)

    assert sorted(shuffled_1.edges()) == sorted(shuffled_2.edges())
    # With 7 edges, different seeds will vary
    assert sorted(shuffled_1.edges()) != sorted(shuffled_3.edges())


def test_timestep_assignments_preserved():
    """Timestep attributes on nodes must remain unmodified across all ablations."""
    g = _sample_graph()
    for cond in ["none", "edge_shuffle", "edge_removed"]:
        ablated = apply_ablation(g, cond, seed=42)
        for node in g.nodes:
            assert ablated.nodes[node]["timestep"] == g.nodes[node]["timestep"]


def test_destination_permutation_preserves_edge_count_and_source_out_degrees():
    """Destination permutation preserves edge count and source out-degree sequence."""
    g = _sample_graph()
    shuffled = edge_shuffle(g, seed=42)
    assert shuffled.number_of_edges() == g.number_of_edges()
    assert sorted(d for _, d in g.out_degree()) == sorted(d for _, d in shuffled.out_degree())
