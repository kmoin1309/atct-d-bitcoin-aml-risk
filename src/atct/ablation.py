"""Controlled topology perturbations with explicit budgets."""

from __future__ import annotations

import networkx as nx
import numpy as np


def degree_preserving_rewire_audited(
    graph: nx.DiGraph,
    fraction: float = 1.0,
    seed: int = 0,
    max_tries_multiplier: int = 20,
) -> tuple[nx.DiGraph, dict[str, object]]:
    """Deterministic directed double-edge swaps preserving exact in/out degrees with audit log."""
    if not 0 <= fraction <= 1:
        raise ValueError("fraction must be in [0, 1]")

    rewired = nx.DiGraph()
    rewired.graph.update(dict(graph.graph))
    for node, data in sorted(graph.nodes(data=True), key=lambda item: str(item[0])):
        rewired.add_node(node, **dict(data))

    edges_sorted = sorted(
        [(u, v, dict(data)) for u, v, data in graph.edges(data=True)],
        key=lambda item: (str(item[0]), str(item[1])),
    )
    for u, v, data in edges_sorted:
        rewired.add_edge(u, v, **data)

    m = len(edges_sorted)
    requested_swaps = int(m * fraction / 2)
    before_in = dict(graph.in_degree())
    before_out = dict(graph.out_degree())
    before_edge_set = set(graph.edges())

    if requested_swaps < 1 or m < 4:
        return rewired, {
            "n_nodes": graph.number_of_nodes(),
            "n_edges": m,
            "requested_swaps": requested_swaps,
            "completed_swaps": 0,
            "swap_success_rate": 0.0,
            "edges_changed_fraction": 0.0,
            "in_degree_preserved": True,
            "out_degree_preserved": True,
            "edge_count_preserved": True,
        }

    rng = np.random.default_rng(seed)
    edge_list = [(u, v) for u, v, _ in edges_sorted]
    edge_set = set(edge_list)
    completed = 0
    max_tries = max(requested_swaps * max_tries_multiplier, 100)

    for _ in range(max_tries):
        if completed >= requested_swaps:
            break
        i = int(rng.integers(0, m))
        j = int(rng.integers(0, m))
        if i == j:
            continue
        u, v = edge_list[i]
        x, y = edge_list[j]
        if u == x or v == y or u == y or x == v:
            continue
        if (u, y) in edge_set or (x, v) in edge_set:
            continue
        # Perform swap: (u, v), (x, y) -> (u, y), (x, v)
        d1 = dict(rewired.edges[u, v])
        d2 = dict(rewired.edges[x, y])
        rewired.remove_edge(u, v)
        rewired.remove_edge(x, y)
        rewired.add_edge(u, y, **d1)
        rewired.add_edge(x, v, **d2)
        edge_set.remove((u, v))
        edge_set.remove((x, y))
        edge_set.add((u, y))
        edge_set.add((x, v))
        edge_list[i] = (u, y)
        edge_list[j] = (x, v)
        completed += 1

    after_edge_set = set(rewired.edges())
    changed_frac = len(before_edge_set - after_edge_set) / float(m)
    diagnostics = {
        "n_nodes": graph.number_of_nodes(),
        "n_edges": m,
        "requested_swaps": requested_swaps,
        "completed_swaps": completed,
        "swap_success_rate": completed / float(requested_swaps),
        "edges_changed_fraction": changed_frac,
        "in_degree_preserved": dict(rewired.in_degree()) == before_in,
        "out_degree_preserved": dict(rewired.out_degree()) == before_out,
        "edge_count_preserved": rewired.number_of_edges() == m,
    }
    return rewired, diagnostics


def degree_preserving_rewire(graph: nx.DiGraph, fraction: float, seed: int) -> nx.DiGraph:
    """Directed double-edge swaps preserve in/out degrees while changing adjacency."""
    rewired, _ = degree_preserving_rewire_audited(graph, fraction=fraction, seed=seed)
    return rewired


def similarity_rewire(graph: nx.DiGraph, fraction: float, seed: int) -> nx.DiGraph:
    """Rewire targets toward nodes with similar weighted in-degree (a heterophily probe)."""
    rng = np.random.default_rng(seed)
    result = graph.copy()
    edges = list(result.edges(data=True))
    budget = int(len(edges) * fraction)
    degree = dict(result.in_degree(weight="weight"))
    for source, target, data in rng.choice(edges, size=min(budget, len(edges)), replace=False):
        candidates = [n for n in result if n != source and not result.has_edge(source, n)]
        if not candidates:
            continue
        replacement = min(candidates, key=lambda n: abs(degree[n] - degree[target]))
        result.remove_edge(source, target)
        result.add_edge(source, replacement, **data)
    return result
