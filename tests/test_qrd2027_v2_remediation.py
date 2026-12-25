"""TDD test suite for QRD 2027 v2 complete scientific remediation."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from atct.baselines import (
    BinaryGraphSAGE,
    ExpandingWindowRF,
    GraphSAGEBinaryStrict,
    HistGradientBoostingBaseline,
    NodeBatch,
    SlidingWindowRF,
    WarmStartDDMRF,
)
from atct.metrics import (
    full_stream_queue_metrics,
    noncircular_block_bootstrap_ci,
    nonparametric_tost_equivalence,
    per_timestep_full_stream_queue_metrics,
    unpaired_bootstrap_delta,
    unpaired_permutation_test,
)
from atct.protocol import LeakageError
from atct.topology import (
    DAG_INVARIANT_FEATURE_NAMES,
    dag_invariant_features,
    scc_anchor_sensitivity,
    scc_reachability_decomposition_with_anchor,
)


def _sample_dag() -> nx.DiGraph:
    g = nx.DiGraph()
    # A small asymmetric DAG where different vertex anchors have very different IN/OUT sizes
    g.add_edges_from([
        ("tx_01", "tx_02"),
        ("tx_02", "tx_03"),
        ("tx_03", "tx_04"),
        ("tx_03", "tx_05"),
        ("tx_05", "tx_06"),
        ("tx_07", "tx_08"),
    ])
    return g


def test_dag_invariants_exact_relabeling_invariance():
    g = _sample_dag()
    f1 = dag_invariant_features(g)
    assert f1.shape == (len(DAG_INVARIANT_FEATURE_NAMES),)
    assert np.all(np.isfinite(f1))

    # Relabel every node with an arbitrary bijection
    mapping = {n: f"relabel_{99 - i:03d}" for i, n in enumerate(sorted(g.nodes()))}
    g_relabeled = nx.relabel_nodes(g, mapping, copy=True)
    f2 = dag_invariant_features(g_relabeled)
    np.testing.assert_allclose(f1, f2, atol=1e-12, rtol=1e-12)

    # Verify known exact values on _sample_dag (8 nodes, 6 edges, 2 WCCs, longest path = 4: 01->02->03->05->06)
    names = {name: f1[i] for i, name in enumerate(DAG_INVARIANT_FEATURE_NAMES)}
    assert np.isclose(names["source_ratio"], 2.0 / 8.0)  # tx_01, tx_07
    assert np.isclose(names["sink_ratio"], 3.0 / 8.0)    # tx_04, tx_06, tx_08
    assert np.isclose(names["isolated_ratio"], 0.0)
    assert np.isclose(names["edge_node_ratio"], 6.0 / 8.0)
    assert np.isclose(names["wcc_ratio"], 2.0 / 8.0)
    assert np.isclose(names["giant_wcc_ratio"], 6.0 / 8.0)
    assert np.isclose(names["dag_longest_path_len"], 4.0)


def test_scc_anchor_sensitivity_exposes_dag_non_invariance():
    g = _sample_dag()
    sens = scc_anchor_sensitivity(g)
    assert set(sens.keys()) == {"lex_max", "lex_min", "max_out_degree", "max_in_degree"}
    for rule, vec in sens.items():
        assert vec.shape == (5,)
        assert np.isclose(vec.sum(), 1.0), f"{rule} ratios must sum to 1"
    # On _sample_dag, lex_min ("tx_01") has 5 descendants (OUT=5/8) whereas lex_max ("tx_08") has 0 (OUT=0)
    assert sens["lex_min"][2] > 0.5
    assert sens["lex_max"][2] == 0.0

    # Also check exact disjointness of partition under any anchor rule
    parts = scc_reachability_decomposition_with_anchor(g, anchor_rule="max_out_degree")
    union = set().union(*parts.values())
    assert union == set(g.nodes())
    assert sum(len(s) for s in parts.values()) == g.number_of_nodes()


def test_full_stream_queue_metrics_partial_identification_bounds():
    # 10 transactions: 2 known illicit (1), 3 known licit (0), 5 unknown (-1)
    labels = np.array([1, -1, 1, -1, 0, -1, 0, -1, -1, 0], dtype=int)
    probs = np.array([0.99, 0.95, 0.90, 0.80, 0.60, 0.40, 0.30, 0.20, 0.10, 0.05], dtype=float)
    res = full_stream_queue_metrics(labels, probs, capacities=(0.20, 0.50), threshold=0.5)

    # Top-20% (K=2): items 0 (illicit) and 1 (unknown)
    assert res["k_20pct"] == 2
    assert res["k_illicit_20pct"] == 1
    assert res["k_licit_20pct"] == 0
    assert res["k_unknown_20pct"] == 1
    assert np.isclose(res["unknown_share_20pct"], 0.5)
    assert np.isclose(res["prec_lb_20pct"], 0.5)
    assert np.isclose(res["prec_ub_20pct"], 1.0)
    assert np.isclose(res["prec_labeled_in_queue_20pct"], 1.0)
    assert np.isclose(res["known_recall_20pct"], 0.5)
    # True recall bounds: lb = 1 / (2 + 4) = 1/6, ub = (1 + 1) / (2 + 1) = 2/3
    assert np.isclose(res["true_recall_lb_20pct"], 1.0 / 6.0)
    assert np.isclose(res["true_recall_ub_20pct"], 2.0 / 3.0)

    # Top-50% (K=5): items 0(1), 1(-1), 2(1), 3(-1), 4(0)
    assert res["k_illicit_50pct"] == 2
    assert res["k_licit_50pct"] == 1
    assert res["k_unknown_50pct"] == 2
    assert np.isclose(res["prec_lb_50pct"], 2.0 / 5.0)
    assert np.isclose(res["prec_ub_50pct"], 4.0 / 5.0)
    assert np.isclose(res["licit_fp_rate_50pct"], 1.0 / 5.0)
    assert np.isclose(res["known_recall_50pct"], 1.0)

    # Threshold >= 0.5: same 5 items
    assert res["n_alerts_thr"] == 5
    assert res["n_unknown_thr"] == 2
    assert np.isclose(res["unknown_share_thr"], 2.0 / 5.0)

    # Per-timestep wrapper
    ts = np.array([35, 35, 35, 35, 35, 36, 36, 36, 36, 36], dtype=int)
    ts_rows = per_timestep_full_stream_queue_metrics(ts, labels, probs, capacities=(0.20,), threshold=0.5)
    assert len(ts_rows) == 2
    assert ts_rows[0]["timestep"] == 35 and ts_rows[1]["timestep"] == 36


def test_noncircular_block_bootstrap_and_unpaired_inference():
    # Step-function break: noncircular bootstrap must never wrap last element with first
    vals = np.array([0.9, 0.9, 0.9, 0.9, 0.1, 0.1, 0.1, 0.1])
    mean, lo, hi = noncircular_block_bootstrap_ci(vals, block_size=3, seed=0, draws=2000)
    assert np.isclose(mean, 0.5)
    assert 0.1 <= lo <= mean <= hi <= 0.9

    # Unpaired delta & permutation on clearly separated arrays
    a = np.array([0.80, 0.81, 0.79, 0.82, 0.80, 0.81])
    b = np.array([0.60, 0.61, 0.59, 0.62, 0.60, 0.61])
    d_mean, d_lo, d_hi = unpaired_bootstrap_delta(a, b, seed=0, draws=2000)
    assert np.isclose(d_mean, 0.20, atol=1e-9)
    assert d_lo > 0.15 and d_hi < 0.25
    p_unp = unpaired_permutation_test(a, b, seed=0, draws=2000)
    assert p_unp < 0.01

    # Nonparametric TOST: tiny delta inside [-0.005, 0.005] is equivalent; large delta is not
    eq = nonparametric_tost_equivalence(np.array([0.001, -0.001, 0.0005, -0.0005, 0.0002, 0.0]), margin=0.005, seed=0)
    assert eq["equivalent"] is True
    neq = nonparametric_tost_equivalence(np.array([0.02, 0.018, 0.021, 0.019, 0.022, 0.02]), margin=0.005, seed=0)
    assert neq["equivalent"] is False


def _synthetic_stream_batches(seed: int = 0) -> tuple[NodeBatch, NodeBatch, dict[str, np.ndarray], dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    n_feat = 16
    tr_ids, tr_ts, tr_raw, tr_y = [], [], [], []
    tr_graphs: dict[int, nx.DiGraph] = {}
    tr_lkp: dict[str, np.ndarray] = {}
    for t in (1, 2, 3):
        g = nx.DiGraph()
        for i in range(24):
            nid = f"tr_{t}_{i}"
            y = 1 if i < 6 else 0
            x = rng.normal(loc=1.2 if y == 1 else -0.4, scale=0.8, size=n_feat)
            g.add_node(nid, timestep=t)
            tr_lkp[nid] = x
            if i < 18:  # 18 labeled, 6 unknown
                tr_ids.append(nid)
                tr_ts.append(t)
                tr_raw.append(x)
                tr_y.append(y)
        for i in range(23):
            g.add_edge(f"tr_{t}_{i}", f"tr_{t}_{i+1}")
        tr_graphs[t] = g

    te_ids, te_ts, te_raw, te_y = [], [], [], []
    te_graphs: dict[int, nx.DiGraph] = {}
    te_lkp: dict[str, np.ndarray] = {}
    for t in (4, 5, 6, 7):
        g = nx.DiGraph()
        for i in range(24):
            nid = f"te_{t}_{i}"
            y = 1 if i < 6 else 0
            # Mild shift at t>=6
            shift = -0.3 if t >= 6 and y == 1 else 0.0
            x = rng.normal(loc=(1.2 + shift) if y == 1 else -0.4, scale=0.8, size=n_feat)
            g.add_node(nid, timestep=t)
            te_lkp[nid] = x
            if i < 18:
                te_ids.append(nid)
                te_ts.append(t)
                te_raw.append(x)
                te_y.append(y)
        for i in range(23):
            g.add_edge(f"te_{t}_{i}", f"te_{t}_{i+1}")
        te_graphs[t] = g

    tr_b = NodeBatch(
        np.asarray(tr_ids), np.asarray(tr_ts, dtype=int), np.vstack(tr_raw),
        np.zeros((len(tr_ids), 0)), np.asarray(tr_y, dtype=int), tr_graphs,
    )
    te_b = NodeBatch(
        np.asarray(te_ids), np.asarray(te_ts, dtype=int), np.vstack(te_raw),
        np.zeros((len(te_ids), 0)), np.asarray(te_y, dtype=int), te_graphs,
    )
    return tr_b, te_b, tr_lkp, te_lkp


def test_hist_gradient_boosting_baseline_fit_predict_and_leakage_guard():
    tr_b, te_b, _, _ = _synthetic_stream_batches()
    model = HistGradientBoostingBaseline(max_leaf_nodes=15, l2_regularization=1.0, max_iter=30, seed=7)
    with pytest.raises(LeakageError):
        model.fit(te_b, cutoff=3)
    model.fit(tr_b, cutoff=3)
    probs = model.predict_proba(te_b)
    assert probs.shape == (len(te_b.labels),)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    preds = model.predict(te_b)
    assert set(np.unique(preds)).issubset({0, 1})


def test_graphsage_depth_direction_and_all_node_prediction():
    tr_b, te_b, tr_lkp, te_lkp = _synthetic_stream_batches()
    # Verify BinaryGraphSAGE layer counts and parameter counts differ cleanly
    m1 = BinaryGraphSAGE(in_channels=16, hidden_channels=16, num_layers=1, direction="bidirectional")
    m2 = BinaryGraphSAGE(in_channels=16, hidden_channels=16, num_layers=2, direction="bidirectional")
    m2_dual = BinaryGraphSAGE(in_channels=16, hidden_channels=16, num_layers=2, direction="directed_dual")
    p1 = sum(p.numel() for p in m1.parameters())
    p2 = sum(p.numel() for p in m2.parameters())
    p2_dual = sum(p.numel() for p in m2_dual.parameters())
    assert p1 < p2 < p2_dual

    # Verify causal 'backward' direction strictly aggregates ONLY from incoming parents u -> v
    g = nx.DiGraph()
    g.add_edge("parent", "child")
    gs_back = GraphSAGEBinaryStrict(seed=7, epochs=3, hidden_channels=8, num_layers=1, direction="backward")
    gs_fwd = GraphSAGEBinaryStrict(seed=7, epochs=3, hidden_channels=8, num_layers=1, direction="forward")
    gs_back.scaler.fit(np.array([[1.0, 0.0], [0.0, 1.0]]))
    gs_fwd.scaler.fit(np.array([[1.0, 0.0], [0.0, 1.0]]))
    _, adj_back, idx_back = gs_back._build_snapshot_pyg_data(g, {"parent": np.array([1.0, 0.0]), "child": np.array([0.0, 1.0])}, 2)
    _, adj_fwd, idx_fwd = gs_fwd._build_snapshot_pyg_data(g, {"parent": np.array([1.0, 0.0]), "child": np.array([0.0, 1.0])}, 2)
    dense_back = adj_back.to_dense().numpy()
    dense_fwd = adj_fwd.to_dense().numpy()
    # In 'backward' (causal parent->child), child row aggregates from parent col, parent row has 0 incoming
    assert dense_back[idx_back["child"], idx_back["parent"]] == 1.0
    assert dense_back[idx_back["parent"], idx_back["child"]] == 0.0
    # In 'forward' (child->parent look-ahead), parent row aggregates from child col, child row has 0
    assert dense_fwd[idx_fwd["parent"], idx_fwd["child"]] == 1.0
    assert dense_fwd[idx_fwd["child"], idx_fwd["parent"]] == 0.0

    # End-to-end fit + predict_all_nodes_proba across all directions
    for direction in ("bidirectional", "backward", "forward", "directed_dual"):
        model = GraphSAGEBinaryStrict(seed=7, epochs=5, hidden_channels=16, num_layers=2, direction=direction)
        model.fit(tr_b, cutoff=3, all_node_raw_lookup=tr_lkp)
        assert model.count_parameters() > 0
        lab_probs = model.predict_proba(te_b, all_node_raw_lookup=te_lkp)
        all_probs = model.predict_all_nodes_proba(te_b.graphs, all_node_raw_lookup=te_lkp)
        assert len(all_probs) == len(te_lkp)  # includes all labeled AND unknown test nodes!
        for i, nid in enumerate(te_b.node_ids):
            assert np.isclose(all_probs[str(nid)], lab_probs[i], atol=1e-6)


def test_adaptive_rf_controls_and_label_delay():
    tr_b, te_b, _, _ = _synthetic_stream_batches()
    # SlidingWindowRF with delay=1 retrains after each snapshot (except after last doesn't affect test, 3 updates before t=5,6,7)
    sw1 = SlidingWindowRF(trees=20, seed=7, min_samples_leaf=2, retrain_window=60, label_delay=1).fit(tr_b, cutoff=3)
    _, p_sw1 = sw1.predict_stream_proba(te_b)
    assert p_sw1.shape == (len(te_b.labels),)
    assert len(sw1.retrain_events) == 3  # retrained before t=5, 6, 7 using t-1 labels

    # SlidingWindowRF with delay=2 cannot use t=4 labels until scoring t=6 (so retrains before t=6, 7 -> 2 retrains)
    sw2 = SlidingWindowRF(trees=20, seed=7, min_samples_leaf=2, retrain_window=60, label_delay=2).fit(tr_b, cutoff=3)
    _, p_sw2 = sw2.predict_stream_proba(te_b)
    assert len(sw2.retrain_events) == 2

    # ExpandingWindowRF keeps growing cumulative training buffer
    exp1 = ExpandingWindowRF(trees=20, seed=7, min_samples_leaf=2, label_delay=1).fit(tr_b, cutoff=3)
    _, p_exp1 = exp1.predict_stream_proba(te_b)
    assert p_exp1.shape == (len(te_b.labels),)
    assert len(exp1.retrain_events) == 3
    assert exp1.last_train_size > len(tr_b.labels)

    # WarmStartDDMRF does NOT fire trivially on first window when error stays near baseline
    ddm = WarmStartDDMRF(
        trees=20, seed=7, min_samples_leaf=2, retrain_window=60, label_delay=1,
        baseline_error_rate=0.25, baseline_n=200,
    ).fit(tr_b, cutoff=3)
    _, p_ddm = ddm.predict_stream_proba(te_b)
    assert p_ddm.shape == (len(te_b.labels),)
    assert len(ddm.retrain_events) <= 3


def test_leakage_feature_mapping_partition_and_affine_scaler_cancellation():
    from pathlib import Path
    import pandas as pd
    from sklearn.preprocessing import StandardScaler

    mapping_path = Path("results/qrd2027_v2_leakage_sensitivity/elliptic_165_feature_mapping.csv")
    assert mapping_path.exists()
    df = pd.read_csv(mapping_path)
    assert len(df) == 165
    assert list(df["elliptic_csv_col_index"]) == list(range(2, 167))
    counts = df["temporal_admissibility"].value_counts().to_dict()
    assert counts["affected_fixed_cutoff_block_575059"] == 72
    assert counts["affected_future_child_tx"] == 30
    assert counts["historically_available_tx_scoped"] == 18
    assert counts["historically_available_parent_tx"] == 30
    assert counts["unverifiable_unidentified"] == 15
    assert sum(counts.values()) == 165

    # Positive affine global z-score cancellation by training-only StandardScaler
    rng = np.random.default_rng(19)
    raw = rng.normal(loc=25.0, scale=4.5, size=(400, 12))
    z_global = (raw - raw.mean(axis=0)) / raw.std(axis=0, ddof=0)
    z_from_raw = StandardScaler().fit(raw[:250]).transform(raw)
    z_from_global = StandardScaler().fit(z_global[:250]).transform(z_global)
    assert np.max(np.abs(z_from_raw - z_from_global)) < 1e-9


def test_full_stream_zero_illicit_snapshot_returns_nan_known_recall():
    # Snapshot with 0 known illicit, 20 known licit, 80 unknown
    labels = np.array([0] * 20 + [-1] * 80)
    probs = np.linspace(0.01, 0.99, 100)
    m = full_stream_queue_metrics(labels, probs, capacities=(0.05,))
    assert np.isnan(m["known_recall_5pct"])
    assert np.isnan(m["known_recall_thr"])
    assert m["prec_lb_5pct"] == 0.0
    assert 0.0 <= m["prec_ub_5pct"] <= 1.0
