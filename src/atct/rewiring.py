"""Attribute-preserving graph controls required by the strict protocol."""

from __future__ import annotations

import copy
import networkx as nx
import numpy as np


def edge_shuffle(graph: nx.DiGraph, seed: int) -> nx.DiGraph:
    """Destination-permuted graph ablation with schema and attribute preservation.

    Permutes destination nodes across existing directed edges under a fixed seed.
    Candidate edges causing self-loops or multi-edges fall back to original targets;
    because a fallback can collide with an already-inserted permuted edge, this
    ablation preserves exact edge count and source out-degree on only 68.03% of
    Elliptic snapshots and in-degree on 0.68% (audited in Table A3). Use
    ``degree_preserving_rewire`` for exact directed degree preservation.
    """
    rng = np.random.default_rng(seed)
    result = nx.DiGraph()
    result.graph.update(copy.deepcopy(graph.graph))
    sorted_nodes = sorted(graph.nodes(data=True), key=lambda x: str(x[0]))
    result.add_nodes_from((node, copy.deepcopy(data)) for node, data in sorted_nodes)
    edges = sorted([(u, v, copy.deepcopy(data)) for u, v, data in graph.edges(data=True)], key=lambda x: (str(x[0]), str(x[1])))
    destinations = [v for _, v, _ in edges]
    rng.shuffle(destinations)
    for index, (source, original_target, data) in enumerate(edges):
        target = destinations[index]
        if source == target or result.has_edge(source, target):
            target = original_target
        result.add_edge(source, target, **data)
    return result


def edge_removed(graph: nx.DiGraph) -> nx.DiGraph:
    """A no-message-passing control that preserves only the node attribute schema."""
    result = nx.DiGraph()
    result.graph.update(copy.deepcopy(graph.graph))
    result.add_nodes_from((node, copy.deepcopy(data)) for node, data in graph.nodes(data=True))
    return result


from .ablation import degree_preserving_rewire


def apply_ablation(graph: nx.DiGraph, condition: str, seed: int) -> nx.DiGraph:
    if condition == "none":
        return graph.copy()
    if condition in {"edge_shuffle", "destination_permuted"}:
        return edge_shuffle(graph, seed)
    if condition == "degree_preserving":
        return degree_preserving_rewire(graph, fraction=1.0, seed=seed)
    if condition == "edge_removed":
        return edge_removed(graph)
    raise ValueError(f"unknown graph ablation: {condition}")
