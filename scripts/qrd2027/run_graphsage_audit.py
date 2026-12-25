"""QRD 2027 Stage 4: Checkpointed, Resumable, Parallel Binary GraphSAGE Relational Audit.

Evaluates GraphSAGEBinaryStrict (clean 2-class head, exact sparse-mm mean aggregation
matching PyG SAGEConv(aggr='mean'), real scaled features on unlabeled nodes with y=-1
loss masking) across:
  - Feature families: local (93), full (165)
  - Graph regimes: none (real), edge_shuffle (destination-permuted),
                   degree_preserving (true directed double-edge swaps), edge_removed
  - Canonical seeds: [7, 19, 31, 43, 59, 71, 83, 97, 109, 127]

Every (feature_family, graph_regime, seed) run is checkpointed immediately to CSV + .npy
probability arrays by the parent process so runs can resume cleanly without race conditions.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import gc
import time
from pathlib import Path

import numpy as np
import pandas as pd

from atct.ablation import degree_preserving_rewire_audited
from atct.adapters.elliptic import EllipticAdapter
from atct.baselines import GraphSAGEBinaryStrict, NodeBatch, select_feature_family
from atct.metrics import binary_risk_metrics, per_timestep_risk_metrics
from atct.protocol import assert_no_temporal_leakage, chronological_split
from atct.rewiring import apply_ablation
from atct.types import GraphSnapshot

OUTPUT_DIR = Path("results/qrd2027")
PROBS_DIR = OUTPUT_DIR / "graphsage_probs"
CUTOFF = 34
DEFAULT_SEEDS = [7, 19, 31, 43, 59, 71, 83, 97, 109, 127]
DEFAULT_FAMILIES = ["local", "full"]
DEFAULT_REGIMES = ["none", "edge_shuffle", "degree_preserving", "edge_removed"]
CAPACITIES = (0.01, 0.02, 0.05)

# Module-level worker state (loaded once per worker process)
_WORKER_DATA = None
_WORKER_SPLIT = None
_WORKER_LOOKUPS: dict[str, tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = {}


def _graph_variant(snapshots: tuple[GraphSnapshot, ...], regime: str, seed: int) -> tuple[GraphSnapshot, ...]:
    return tuple(
        GraphSnapshot(s.timestamp, apply_ablation(s.graph, regime, seed + int(s.timestamp)), s.label)
        for s in snapshots
    )


def _build_batch_and_lookup(data, snapshots: tuple[GraphSnapshot, ...], family: str) -> tuple[NodeBatch, dict[str, np.ndarray]]:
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
    raw = select_feature_family(data.raw_features.loc[node_ids].to_numpy(dtype=float), family)
    topo = np.zeros((len(rows), 0), dtype=float)
    graphs = {int(s.timestamp): s.graph for s in snapshots}

    ordered_nodes = sorted(snap_nodes)
    all_raw = select_feature_family(data.raw_features.loc[ordered_nodes].to_numpy(dtype=float), family)
    lookup = {nid: all_raw[i] for i, nid in enumerate(ordered_nodes)}
    return NodeBatch(node_ids, timestamps, raw, topo, labels, graphs), lookup


def _init_worker(families: list[str]) -> None:
    global _WORKER_DATA, _WORKER_SPLIT, _WORKER_LOOKUPS
    import torch
    torch.set_num_threads(1)
    adapter = EllipticAdapter("data/raw/elliptic", cutoff=CUTOFF, verify_canonical_counts=True)
    _WORKER_DATA = adapter.load()
    _WORKER_SPLIT = chronological_split(_WORKER_DATA.snapshots, CUTOFF)
    _WORKER_LOOKUPS = {}
    for fam in families:
        _, tr_l = _build_batch_and_lookup(_WORKER_DATA, _WORKER_SPLIT.train, fam)
        _, te_l = _build_batch_and_lookup(_WORKER_DATA, _WORKER_SPLIT.test, fam)
        _WORKER_LOOKUPS[fam] = (tr_l, te_l)


def _run_one_job(job: tuple[str, str, int, int, int]) -> tuple[dict, list[dict], str, np.ndarray]:
    fam, regime, seed, epochs, hidden = job
    t0 = time.perf_counter()
    tr_lookup, te_lookup = _WORKER_LOOKUPS[fam]
    tr_snaps = _graph_variant(_WORKER_SPLIT.train, regime, seed)
    te_snaps = _graph_variant(_WORKER_SPLIT.test, regime, seed)
    tr_b, _ = _build_batch_and_lookup(_WORKER_DATA, tr_snaps, fam)
    te_b, _ = _build_batch_and_lookup(_WORKER_DATA, te_snaps, fam)

    model = GraphSAGEBinaryStrict(seed=seed, epochs=epochs, hidden_channels=hidden)
    model.fit(tr_b, CUTOFF, all_node_raw_lookup=tr_lookup)
    probs = model.predict_proba(te_b, all_node_raw_lookup=te_lookup)

    met = binary_risk_metrics(te_b.labels, probs, threshold=0.5, capacities=CAPACITIES)
    dt = time.perf_counter() - t0
    row = {
        "model": "GraphSAGEBinaryStrict",
        "feature_family": fam,
        "n_features": int(tr_b.raw.shape[1]),
        "control": "base",
        "graph_regime": regime,
        "evaluation_regime": "static_held_out",
        "seed": int(seed),
        "epochs": int(epochs),
        "hidden_channels": int(hidden),
        "elapsed_sec": round(dt, 2),
        **met,
    }
    ts_rows = [
        {
            "model": "GraphSAGEBinaryStrict",
            "feature_family": fam,
            "control": "base",
            "graph_regime": regime,
            "seed": int(seed),
            **r,
        }
        for r in per_timestep_risk_metrics(te_b.timestamps, te_b.labels, probs, threshold=0.5, capacities=CAPACITIES)
    ]
    prob_fname = f"{fam}__{regime}__seed{seed}.npy"
    del model, tr_b, te_b, tr_snaps, te_snaps
    gc.collect()
    return row, ts_rows, prob_fname, probs.astype(np.float32)


def _export_rewiring_diagnostics(data, seeds: list[int]) -> None:
    diag_path = OUTPUT_DIR / "rewiring_diagnostics.csv"
    if diag_path.exists():
        return
    rows = []
    for seed in seeds[:3]:
        for snap in data.snapshots:
            t = int(snap.timestamp)
            _, diag = degree_preserving_rewire_audited(snap.graph, fraction=1.0, seed=seed + t)
            rows.append({"seed": seed, "timestep": t, "regime": "degree_preserving", **diag})
            shuf = apply_ablation(snap.graph, "edge_shuffle", seed + t)
            in_ok = dict(shuf.in_degree()) == dict(snap.graph.in_degree())
            out_ok = dict(shuf.out_degree()) == dict(snap.graph.out_degree())
            before_edges = set(snap.graph.edges())
            after_edges = set(shuf.edges())
            m = max(len(before_edges), 1)
            rows.append({
                "seed": seed,
                "timestep": t,
                "regime": "edge_shuffle",
                "n_nodes": snap.graph.number_of_nodes(),
                "n_edges": len(before_edges),
                "requested_swaps": 0,
                "completed_swaps": 0,
                "swap_success_rate": float("nan"),
                "edges_changed_fraction": len(before_edges - after_edges) / float(m),
                "in_degree_preserved": in_ok,
                "out_degree_preserved": out_ok,
                "edge_count_preserved": len(after_edges) == len(before_edges),
            })
    pd.DataFrame(rows).to_csv(diag_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--families", nargs="+", default=DEFAULT_FAMILIES)
    parser.add_argument("--regimes", nargs="+", default=DEFAULT_REGIMES)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PROBS_DIR.mkdir(parents=True, exist_ok=True)

    # Leakage assertion & rewiring diagnostics in parent before launching workers
    data = EllipticAdapter("data/raw/elliptic", cutoff=CUTOFF, verify_canonical_counts=True).load()
    split = chronological_split(data.snapshots, CUTOFF)
    assert_no_temporal_leakage(
        split,
        normalisation_node_ids=[node for snap in split.train for node in snap.graph.nodes],
    )
    _export_rewiring_diagnostics(data, args.seeds)
    del data, split
    gc.collect()

    per_seed_csv = OUTPUT_DIR / "graphsage_per_seed.csv"
    per_ts_csv = OUTPUT_DIR / "graphsage_per_timestep.csv"

    completed: set[tuple[str, str, int]] = set()
    if per_seed_csv.exists():
        prev = pd.read_csv(per_seed_csv)
        for r in prev.itertuples(index=False):
            completed.add((str(r.feature_family), str(r.graph_regime), int(r.seed)))
        print(f"Resuming GraphSAGE audit: {len(completed)} runs already completed.", flush=True)

    jobs = [
        (fam, regime, int(seed), int(args.epochs), int(args.hidden))
        for fam in args.families
        for regime in args.regimes
        for seed in args.seeds
        if (fam, regime, int(seed)) not in completed
    ]
    total_runs = len(args.families) * len(args.regimes) * len(args.seeds)
    done = len(completed)
    print(f"Dispatching {len(jobs)} pending GraphSAGE jobs (hidden={args.hidden}, epochs={args.epochs}, workers={args.workers})...", flush=True)

    t_start = time.perf_counter()
    if not jobs:
        print("All requested GraphSAGE jobs already complete.")
        return

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(list(args.families),),
    ) as pool:
        future_map = {pool.submit(_run_one_job, job): job for job in jobs}
        for fut in concurrent.futures.as_completed(future_map):
            row, ts_rows, prob_fname, probs = fut.result()
            done += 1
            np.save(PROBS_DIR / prob_fname, probs)

            write_hdr = not per_seed_csv.exists()
            with per_seed_csv.open("a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row.keys()))
                if write_hdr:
                    w.writeheader()
                w.writerow(row)

            ts_hdr = not per_ts_csv.exists()
            with per_ts_csv.open("a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(ts_rows[0].keys()))
                if ts_hdr:
                    w.writeheader()
                w.writerows(ts_rows)

            print(
                f"[{done}/{total_runs}] fam={row['feature_family']:5s} reg={row['graph_regime']:17s} "
                f"seed={row['seed']:3d} | {row['elapsed_sec']:5.1f}s | "
                f"AP={row['ap']:.4f} R@5%={row['recall_at_5pct']:.4f} Brier={row['brier']:.4f} F1={row['f1']:.4f}",
                flush=True,
            )

    print(f"GraphSAGE audit finished in {(time.perf_counter() - t_start)/60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
