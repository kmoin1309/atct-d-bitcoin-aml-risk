"""A controllable temporal graph stream for end-to-end protocol validation."""

from __future__ import annotations

import networkx as nx
import numpy as np

from .types import GraphSnapshot


def make_stream(snapshots: int, nodes: int, drift_at: int, seed: int) -> list[GraphSnapshot]:
    """Generate a stream whose anomaly mechanism changes after `drift_at`.

    This is intentionally not a proxy for a real blockchain. It permits deterministic
    tests that the pipeline reacts to an observed shift without test-label leakage.
    """
    rng = np.random.default_rng(seed)
    stream: list[GraphSnapshot] = []
    for t in range(snapshots):
        after_drift = t >= drift_at
        anomaly_probability = 0.22 if not after_drift else 0.42
        label = int(rng.random() < anomaly_probability)
        graph = nx.DiGraph()
        graph.add_nodes_from(range(nodes))
        base = 0.035 if not after_drift else 0.025
        for source in range(nodes):
            for target in range(nodes):
                if source == target:
                    continue
                p = base
                # Before drift, anomalous periods create hub-like flow. Afterwards they
                # create distributed cyclic motifs: a deliberately changed mechanism.
                if label and not after_drift and (source == 0 or target == 0):
                    p += 0.19
                if label and after_drift and (target - source) % 7 == 0:
                    p += 0.12
                if rng.random() < p:
                    graph.add_edge(source, target, weight=float(rng.lognormal(0, 0.6)))
        stream.append(GraphSnapshot(timestamp=t, graph=graph, label=label))
    return stream
