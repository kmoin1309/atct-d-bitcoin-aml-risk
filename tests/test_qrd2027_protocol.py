"""TDD tests for QRD 2027 rolling-origin temporal validation splits."""

from __future__ import annotations

import networkx as nx
import pytest

from atct.protocol import rolling_origin_splits
from atct.types import GraphSnapshot


def test_rolling_origin_splits_enforce_chronological_isolation():
    snapshots = []
    for t in range(1, 35):
        g = nx.DiGraph(timestep=t)
        g.add_node(f"n_{t}_a", timestep=t)
        g.add_node(f"n_{t}_b", timestep=t)
        g.add_edge(f"n_{t}_a", f"n_{t}_b")
        snapshots.append(GraphSnapshot(timestamp=t, graph=g, label=0))

    origins = ((18, 22), (22, 26), (26, 30), (30, 34))
    folds = rolling_origin_splits(snapshots, origins=origins)
    assert len(folds) == 4

    for (train_end, val_end), fold in zip(origins, folds):
        assert fold.cutoff == train_end
        train_ts = [s.timestamp for s in fold.train]
        val_ts = [s.timestamp for s in fold.test]
        assert train_ts == list(range(1, train_end + 1))
        assert val_ts == list(range(train_end + 1, val_end + 1))
        assert not (fold.train_nodes & fold.test_nodes)


def test_rolling_origin_splits_rejects_invalid_bounds():
    snapshots = [GraphSnapshot(timestamp=t, graph=nx.DiGraph(), label=0) for t in range(1, 10)]
    with pytest.raises(ValueError):
        rolling_origin_splits(snapshots, origins=((5, 5),))
