"""Smoke test & wall-clock / memory benchmark for QRD 2027 full experiment planning."""

from __future__ import annotations

import resource
import time

import numpy as np

from atct.ablation import degree_preserving_rewire_audited
from atct.adapters.elliptic import EllipticAdapter
from atct.baselines import (
    GraphSAGEBinaryStrict,
    LogisticRegressionBaseline,
    MLPBaseline,
    NodeBatch,
    RawFeatureRandomForest,
    select_feature_family,
)
from atct.metrics import binary_risk_metrics
from atct.protocol import chronological_split


def _rss_mb() -> float:
    # macOS ru_maxrss is in bytes
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def _build_batch(data, snapshots, family: str) -> tuple[NodeBatch, dict[str, np.ndarray]]:
    rows = []
    snap_nodes = set()
    for snap in snapshots:
        for node in sorted(snap.graph.nodes(), key=str):
            snap_nodes.add(str(node))
            attrs = snap.graph.nodes[node]
            if int(attrs.get("timestep", snap.timestamp)) != snap.timestamp:
                continue
            lbl = data.labels.get(str(node), np.nan)
            if not np.isnan(lbl):
                rows.append((str(node), int(snap.timestamp), int(lbl)))
    node_ids = np.asarray([r[0] for r in rows])
    timestamps = np.asarray([r[1] for r in rows], dtype=int)
    labels = np.asarray([r[2] for r in rows], dtype=int)
    raw_full = data.raw_features.loc[node_ids].to_numpy(dtype=float)
    raw = select_feature_family(raw_full, family)
    topo = np.zeros((len(rows), 0), dtype=float)
    graphs = {int(s.timestamp): s.graph for s in snapshots}

    # Build lookup strictly for nodes present in these snapshots only (no cross-cutoff leakage)
    ordered_nodes = sorted(snap_nodes)
    all_raw = select_feature_family(data.raw_features.loc[ordered_nodes].to_numpy(dtype=float), family)
    lookup = {nid: all_raw[i] for i, nid in enumerate(ordered_nodes)}
    return NodeBatch(node_ids, timestamps, raw, topo, labels, graphs), lookup


def main() -> None:
    t0 = time.perf_counter()
    data = EllipticAdapter("data/raw/elliptic", cutoff=34, verify_canonical_counts=True).load()
    split = chronological_split(data.snapshots, 34)
    print(f"[Load] {time.perf_counter() - t0:.2f}s | RSS={_rss_mb():.1f} MB", flush=True)

    # 1. Rewiring timing + swap success diagnostics across all 49 snapshots
    t1 = time.perf_counter()
    rates = []
    changed = []
    for snap in data.snapshots:
        _, diag = degree_preserving_rewire_audited(snap.graph, fraction=1.0, seed=7 + snap.timestamp)
        assert diag["in_degree_preserved"] and diag["out_degree_preserved"] and diag["edge_count_preserved"]
        rates.append(diag["swap_success_rate"])
        changed.append(diag["edges_changed_fraction"])
    print(
        f"[Degree-preserving rewire x49] {time.perf_counter() - t1:.2f}s | "
        f"mean swap_rate={np.mean(rates):.4f} (min={np.min(rates):.4f}) | "
        f"mean edges_changed={np.mean(changed):.4f}",
        flush=True,
    )

    # 2. Tabular 1-seed smoke timing (full 165 features)
    train_full, train_lookup_full = _build_batch(data, split.train, "full")
    test_full, test_lookup_full = _build_batch(data, split.test, "full")

    for cls, kwargs in (
        (LogisticRegressionBaseline, {"C": 1.0, "seed": 7}),
        (RawFeatureRandomForest, {"trees": 300, "seed": 7}),
        (MLPBaseline, {"alpha": 1e-3, "max_iter": 150, "seed": 7}),
    ):
        ts = time.perf_counter()
        m = cls(**kwargs).fit(train_full, 34)
        p = m.predict_proba(test_full)
        res = binary_risk_metrics(test_full.labels, p)
        print(
            f"[{cls.name} full seed=7] {time.perf_counter() - ts:.2f}s | "
            f"AP={res['ap']:.4f} F1={res['f1']:.4f} R@5%={res['recall_at_5pct']:.4f} Brier={res['brier']:.4f}",
            flush=True,
        )

    # 3. GraphSAGEBinaryStrict 1-seed timing on local (93) and full (165)
    train_loc, train_lookup_loc = _build_batch(data, split.train, "local")
    test_loc, test_lookup_loc = _build_batch(data, split.test, "local")

    for fam, tr_b, tr_l, te_b, te_l in (
        ("local", train_loc, train_lookup_loc, test_loc, test_lookup_loc),
        ("full", train_full, train_lookup_full, test_full, test_lookup_full),
    ):
        ts = time.perf_counter()
        g = GraphSAGEBinaryStrict(seed=7, epochs=200).fit(tr_b, 34, all_node_raw_lookup=tr_l)
        p = g.predict_proba(te_b, all_node_raw_lookup=te_l)
        res = binary_risk_metrics(te_b.labels, p)
        dt = time.perf_counter() - ts
        print(
            f"[GraphSAGEBinaryStrict {fam} seed=7] {dt:.2f}s | RSS={_rss_mb():.1f} MB | "
            f"AP={res['ap']:.4f} F1={res['f1']:.4f} R@5%={res['recall_at_5pct']:.4f} Brier={res['brier']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
