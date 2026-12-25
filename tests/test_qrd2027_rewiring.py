"""TDD tests for QRD 2027 audited directed degree-preserving rewiring."""

from __future__ import annotations

import networkx as nx

from atct.ablation import degree_preserving_rewire_audited
from atct.rewiring import apply_ablation


def test_degree_preserving_rewire_audited_preserves_exact_degrees_and_reports_swaps():
    g = nx.DiGraph()
    edges = [
        ("a", "b"), ("b", "c"), ("c", "d"), ("d", "e"), ("e", "f"),
        ("f", "a"), ("a", "c"), ("b", "d"), ("c", "e"), ("d", "f"),
        ("e", "a"), ("f", "b"),
    ]
    for u, v in edges:
        g.add_edge(u, v, weight=1.0)
    for n in g.nodes:
        g.nodes[n]["timestep"] = 1

    before_in = dict(g.in_degree())
    before_out = dict(g.out_degree())
    before_edges = set(g.edges())

    rewired, diag = degree_preserving_rewire_audited(g, fraction=1.0, seed=42)

    assert dict(rewired.in_degree()) == before_in
    assert dict(rewired.out_degree()) == before_out
    assert rewired.number_of_edges() == g.number_of_edges()
    assert rewired.number_of_nodes() == g.number_of_nodes()
    assert diag["requested_swaps"] > 0
    assert diag["completed_swaps"] > 0
    assert 0.0 < diag["swap_success_rate"] <= 1.0
    assert diag["in_degree_preserved"] is True
    assert diag["out_degree_preserved"] is True
    assert set(rewired.edges()) != before_edges


def test_apply_ablation_supports_degree_preserving_condition():
    g = nx.DiGraph([("a", "b"), ("b", "c"), ("c", "d"), ("d", "a"), ("a", "c"), ("b", "d")])
    h = apply_ablation(g, "degree_preserving", seed=7)
    assert dict(h.in_degree()) == dict(g.in_degree())
    assert dict(h.out_degree()) == dict(g.out_degree())
    assert h.number_of_edges() == g.number_of_edges()
