import networkx as nx
import pytest

from atct.protocol import LeakageError, chronological_split
from atct.types import GraphSnapshot


def test_leakage_guard_rejects_deliberately_leaky_node_identity():
    train = GraphSnapshot(1, nx.DiGraph([("transaction-x", "transaction-y")]))
    test = GraphSnapshot(2, nx.DiGraph([("transaction-x", "transaction-z")]))
    with pytest.raises(LeakageError, match="node identities"):
        chronological_split([train, test], cutoff=1)
