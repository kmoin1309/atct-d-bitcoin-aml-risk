import networkx as nx
import numpy as np

from atct.baselines import NodeBatch, TopoAugmentedRF


def test_topo_augmented_rf_excludes_failed_causal_features():
    node_ids = np.asarray(["a", "b", "c", "d"])
    graph = nx.DiGraph([("a", "b"), ("c", "d")])
    batch = NodeBatch(node_ids, np.ones(4, dtype=int), np.asarray([[0.0], [1.0], [0.1], [0.9]]), np.ones((4, 3)), np.asarray([0, 1, 0, 1]), {1: graph})
    # The simulated causal screen retained only index 1; indices 0 and 2 failed it.
    model = TopoAugmentedRF(np.asarray([1], dtype=int), ("topo_a", "topo_b", "topo_c"), trees=5, seed=1).fit(batch, cutoff=1)
    assert model.feature_names == ("raw_000", "topo_b")
    assert "topo_a" not in model.feature_names and "topo_c" not in model.feature_names
