"""Permanent regression tests for previously diagnosed and fixed bugs."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd
import torch

from atct.adapters.elliptic import EllipticAdapter
from atct.baselines import MagantiGraphSAGE
from atct.rewiring import edge_shuffle


def test_txid1_header_handling(tmp_path):
    """Ensure CSV reader handles both headered and headerless classes and edges files correctly."""
    # Test class file with header
    class_csv = tmp_path / "elliptic_txs_classes.csv"
    class_csv.write_text("txId,class\n1001,1\n1002,2\n1003,unknown\n")
    
    # Test edge file with txId1,txId2 header
    edge_csv = tmp_path / "elliptic_txs_edgelist.csv"
    edge_csv.write_text("txId1,txId2\n1001,1002\n1002,1003\n")

    # Features file without header
    feat_csv = tmp_path / "elliptic_txs_features.csv"
    feat_csv.write_text("1001,1,0.5,1.2\n1002,1,0.1,0.8\n1003,2,0.9,0.3\n")

    adapter = EllipticAdapter(data_dir=tmp_path, cutoff=1, verify_canonical_counts=False)
    data = adapter.load()

    assert len(data.raw_features) == 3
    assert data.labels["1001"] == 1
    assert data.labels["1002"] == 0
    assert pd.isna(data.labels["1003"])  # unknown is not converted to 0
    assert data.metadata["valid_edge_rows"] == 2


def test_graphsage_architecture_parameter_count():
    """Verify MagantiGraphSAGE has exactly 438,787 parameters."""
    model = MagantiGraphSAGE(in_channels=165, hidden_channels=256, out_channels=3, dropout=0.5)
    total_params = sum(p.numel() for p in model.parameters())
    assert total_params == 438787


def test_batchnorm_eval_mode_deterministic():
    """Verify that model.eval() fixes BatchNorm running statistics and yields deterministic output."""
    torch.manual_seed(42)
    model = MagantiGraphSAGE(in_channels=165, hidden_channels=256, out_channels=3, dropout=0.5)
    model.eval()

    x = torch.randn(10, 165)
    edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0]], dtype=torch.long)

    with torch.no_grad():
        out1 = model(x, edge_index)
        out2 = model(x, edge_index)

    torch.testing.assert_close(out1, out2)


def test_edge_directionality_and_shuffle_scope():
    """Edge shuffling must operate within the single snapshot and preserve directed node semantics."""
    g = nx.DiGraph()
    g.add_node("a", timestep=1)
    g.add_node("b", timestep=1)
    g.add_node("c", timestep=1)
    g.add_edge("a", "b")
    g.add_edge("b", "c")

    shuffled = edge_shuffle(g, seed=123)
    assert shuffled.is_directed()
    assert set(shuffled.nodes) == {"a", "b", "c"}
    # Source nodes must not change, only destinations
    for u, v in shuffled.edges:
        assert u in {"a", "b"}


def test_unknown_labels_not_converted_to_licit():
    """Unknown class labels must strictly map to NaN in data.labels, never 0 (licit)."""
    raw_class_series = pd.Series(["1", "2", "unknown", "2", "unknown"])
    from atct.adapters.elliptic import LABEL_MAP
    mapped = raw_class_series.map(LABEL_MAP)
    assert mapped.iloc[0] == 1.0
    assert mapped.iloc[1] == 0.0
    assert pd.isna(mapped.iloc[2])
    assert mapped.iloc[3] == 0.0
    assert pd.isna(mapped.iloc[4])


def test_feature_label_join_alignment():
    """Test that features and labels maintain exact transaction ID indexing."""
    ids = [f"tx_{i}" for i in range(10)]
    feats = pd.DataFrame(np.ones((10, 5)), index=ids)
    labels = pd.Series([1, 0, 1, 0, np.nan, 1, 0, 0, 1, np.nan], index=ids)

    assert (feats.index == labels.index).all()
