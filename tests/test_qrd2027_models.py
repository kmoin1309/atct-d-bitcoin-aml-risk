"""TDD tests for QRD 2027 feature-family splits, LR/MLP baselines, and binary GraphSAGE."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest
import torch

from atct.baselines import (
    AGG_FEATURE_SLICE,
    LOCAL_FEATURE_SLICE,
    BinaryGraphSAGE,
    GraphSAGEBinaryStrict,
    LogisticRegressionBaseline,
    MLPBaseline,
    NodeBatch,
    RawFeatureRandomForest,
    select_feature_family,
)
from atct.protocol import LeakageError


def _make_toy_batch(n_per_t: int = 30, timesteps=(1, 2, 3), n_features: int = 165, seed: int = 0) -> NodeBatch:
    rng = np.random.default_rng(seed)
    node_ids, ts, raw_rows, labels = [], [], [], []
    graphs = {}
    for t in timesteps:
        g = nx.DiGraph(timestep=t)
        ids_t = [f"tx_{t}_{i}" for i in range(n_per_t)]
        for idx, nid in enumerate(ids_t):
            g.add_node(nid, timestep=t)
            if idx > 0:
                g.add_edge(ids_t[idx - 1], nid, weight=1.0)
        # Add 2 unlabeled nodes in graph to verify unknown-node masking
        g.add_node(f"unk_{t}_0", timestep=t)
        g.add_edge(ids_t[0], f"unk_{t}_0", weight=1.0)
        graphs[t] = g

        y_t = (rng.random(n_per_t) < 0.25).astype(int)
        y_t[0], y_t[1] = 1, 0
        x_t = rng.normal(0.0, 1.0, size=(n_per_t, n_features))
        x_t[y_t == 1, 0] += 2.0  # signal in local
        x_t[y_t == 1, 95] += 2.0  # signal in agg
        node_ids.extend(ids_t)
        ts.extend([t] * n_per_t)
        raw_rows.append(x_t)
        labels.append(y_t)

    raw = np.vstack(raw_rows)
    topo = np.zeros((len(node_ids), 55), dtype=float)
    return NodeBatch(
        node_ids=np.asarray(node_ids),
        timestamps=np.asarray(ts, dtype=int),
        raw=raw,
        topology=topo,
        labels=np.concatenate(labels),
        graphs=graphs,
    )


def test_feature_family_slices_match_elliptic_93_local_72_agg():
    assert LOCAL_FEATURE_SLICE == slice(0, 93)
    assert AGG_FEATURE_SLICE == slice(93, 165)
    x = np.arange(1650, dtype=float).reshape(10, 165)
    assert select_feature_family(x, "local").shape == (10, 93)
    assert select_feature_family(x, "agg").shape == (10, 72)
    assert select_feature_family(x, "full").shape == (10, 165)
    assert np.array_equal(
        np.hstack([select_feature_family(x, "local"), select_feature_family(x, "agg")]),
        select_feature_family(x, "full"),
    )


def test_binary_graphsage_has_two_outputs_no_unused_third_logit():
    model = BinaryGraphSAGE(in_channels=93, hidden_channels=64, dropout=0.5)
    assert model.out_proj.out_features == 2
    x = torch.randn(8, 93)
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
    logits = model(x, edge_index)
    assert logits.shape == (8, 2)


def test_sparse_mean_sage_layer_matches_pyg_sageconv_exact():
    """Verify sparse-mm mean aggregation matches PyG SAGEConv(aggr='mean') to 1e-5."""
    from torch_geometric.nn import SAGEConv
    from atct.baselines import SparseMeanSAGEConv, build_row_norm_adj

    torch.manual_seed(0)
    x = torch.randn(12, 16)
    edge_index = torch.tensor(
        [[0, 1, 1, 2, 3, 4, 5, 0, 6, 7], [1, 0, 2, 1, 4, 3, 0, 5, 7, 6]],
        dtype=torch.long,
    )
    pyg_conv = SAGEConv(16, 16, aggr="mean")
    fast_conv = SparseMeanSAGEConv(16, 16)
    with torch.no_grad():
        fast_conv.lin_l.weight.copy_(pyg_conv.lin_l.weight)
        fast_conv.lin_l.bias.copy_(pyg_conv.lin_l.bias)
        fast_conv.lin_r.weight.copy_(pyg_conv.lin_r.weight)

    adj = build_row_norm_adj(x.size(0), edge_index)
    out_pyg = pyg_conv(x, edge_index)
    out_fast = fast_conv(x, adj)
    torch.testing.assert_close(out_fast, out_pyg, atol=1e-5, rtol=1e-5)


def test_graphsage_scaler_fits_all_training_nodes_when_lookup_provided():
    """Fitting StandardScaler on all t<=cutoff snapshot nodes avoids unlabeled outlier blowup."""
    train = _make_toy_batch(timesteps=(1, 2), n_features=165, seed=3)
    lookup = {str(nid): train.raw[i] for i, nid in enumerate(train.node_ids)}
    lookup["unk_1_0"] = np.full(165, 100.0)
    lookup["unk_2_0"] = np.full(165, -100.0)
    model = GraphSAGEBinaryStrict(seed=7, epochs=3, hidden_channels=16)
    model.fit(train, cutoff=2, all_node_raw_lookup=lookup)
    scaled_unk = model.scaler.transform(np.array([lookup["unk_1_0"]]))
    assert np.abs(scaled_unk).max() < 20.0


def test_all_qrd_models_support_predict_proba_and_enforce_cutoff():
    train = _make_toy_batch(timesteps=(1, 2), seed=1)
    test = _make_toy_batch(timesteps=(3,), seed=2)

    for model in (
        LogisticRegressionBaseline(seed=7),
        MLPBaseline(seed=7, max_iter=30),
        RawFeatureRandomForest(trees=20, seed=7),
        GraphSAGEBinaryStrict(seed=7, epochs=5, hidden_channels=32),
    ):
        with pytest.raises(LeakageError):
            model.fit(test, cutoff=2)

        model.fit(train, cutoff=2)
        probs = model.predict_proba(test)
        preds = model.predict(test)
        assert probs.shape == (len(test.labels),)
        assert np.all((probs >= 0.0) & (probs <= 1.0))
        assert np.isfinite(probs).all()
        assert preds.shape == (len(test.labels),)
        assert set(np.unique(preds)).issubset({0, 1})
