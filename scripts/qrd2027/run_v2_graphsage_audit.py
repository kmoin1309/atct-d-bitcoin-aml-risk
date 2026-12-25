"""QRD 2027 v2 Stage 4: Checkpointed Depth- & Direction-Controlled Binary GraphSAGE Audit
with Full-Stream (N=67,504) Partial-Identification Queue Evaluation.

Evaluates GraphSAGEBinaryStrict (hidden=128, epochs=120, patience=40, all_train_nodes scaler)
across 10 canonical seeds for:
  1. Depth ablation on local (93) features (bidirectional):
       - 1-layer: none (real), edge_removed
       - 2-layer: none (real), edge_removed, degree_preserving
       - 3-layer: none (real), edge_removed
  2. Direction ablation on local (93) features (real graph 'none'):
       - 2-layer: backward (causal u->v), forward (look-ahead v->u), directed_dual (separate in+out)
       - 3-layer: backward (causal u->v), directed_dual (separate in+out)
  3. Full-feature 3-layer bidirectional baseline ('none', real graph) for full-stream N=67,504 audit
     (also verifies exact reproducibility against preserved v1 3-layer 80-run sweep).

Writes exclusively to results/qrd2027_v2/, preserving results/qrd2027/ untouched.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import gc
import os
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd

from atct.adapters.elliptic import EllipticAdapter
from atct.baselines import GraphSAGEBinaryStrict, NodeBatch, select_feature_family
from atct.metrics import (
    binary_risk_metrics,
    full_stream_queue_metrics,
    per_timestep_full_stream_queue_metrics,
    per_timestep_risk_metrics,
)
from atct.protocol import assert_no_temporal_leakage, chronological_split
from atct.rewiring import apply_ablation
from atct.types import GraphSnapshot

OUTPUT_DIR = Path("results/qrd2027_v2")
PROBS_DIR = OUTPUT_DIR / "graphsage_probs"
CUTOFF = 34
DEFAULT_SEEDS = [7, 19, 31, 43, 59, 71, 83, 97, 109, 127]
CAPACITIES = (0.01, 0.02, 0.05, 0.10)

# Frozen v2 architecture/regime suite (13 configurations x 10 seeds = 130 checkpointed runs)
DEFAULT_CONFIGS = [
    # Depth ablation on local (bidirectional)
    ("local", 1, "bidirectional", "none"),
    ("local", 1, "bidirectional", "edge_removed"),
    ("local", 2, "bidirectional", "none"),
    ("local", 2, "bidirectional", "edge_removed"),
    ("local", 2, "bidirectional", "degree_preserving"),
    ("local", 3, "bidirectional", "none"),
    ("local", 3, "bidirectional", "edge_removed"),
    # Direction ablation on local (real graph)
    ("local", 2, "backward", "none"),
    ("local", 2, "forward", "none"),
    ("local", 2, "directed_dual", "none"),
    ("local", 3, "backward", "none"),
    ("local", 3, "directed_dual", "none"),
    # Full-feature 3-layer baseline for full-stream N=67,504 audit + v1 parity check
    ("full", 3, "bidirectional", "none"),
]

_WORKER_DATA = None
_WORKER_SPLIT = None
_WORKER_LOOKUPS: dict[str, tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = {}
_WORKER_ALL_TEST_META: dict = {}


def _graph_variant(snapshots: tuple[GraphSnapshot, ...], regime: str, seed: int) -> tuple[GraphSnapshot, ...]:
    if regime == "none":
        return snapshots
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
    global _WORKER_DATA, _WORKER_SPLIT, _WORKER_LOOKUPS, _WORKER_ALL_TEST_META
    import torch
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    torch.set_num_threads(1)

    _WORKER_DATA = EllipticAdapter("data/raw/elliptic", cutoff=CUTOFF, verify_canonical_counts=True).load()
    _WORKER_SPLIT = chronological_split(_WORKER_DATA.snapshots, CUTOFF)
    _WORKER_LOOKUPS = {}
    for fam in families:
        _, tr_l = _build_batch_and_lookup(_WORKER_DATA, _WORKER_SPLIT.train, fam)
        _, te_l = _build_batch_and_lookup(_WORKER_DATA, _WORKER_SPLIT.test, fam)
        _WORKER_LOOKUPS[fam] = (tr_l, te_l)

    all_rows = []
    for snap in _WORKER_SPLIT.test:
        t = int(snap.timestamp)
        for node in sorted(snap.graph.nodes(), key=str):
            if int(snap.graph.nodes[node].get("timestep", t)) != t:
                continue
            lbl = _WORKER_DATA.labels.get(str(node), np.nan)
            all_rows.append((str(node), t, -1 if np.isnan(lbl) else int(lbl)))
    _WORKER_ALL_TEST_META = {
        "node_ids": [r[0] for r in all_rows],
        "timestamps": np.asarray([r[1] for r in all_rows], dtype=int),
        "labels_full": np.asarray([r[2] for r in all_rows], dtype=int),
    }


def _run_one_job(job: tuple[str, int, str, str, int, int, int]) -> dict:
    fam, num_layers, direction, regime, seed, epochs, hidden = job
    t0 = time.perf_counter()
    tr_lookup, te_lookup = _WORKER_LOOKUPS[fam]
    tr_snaps = _graph_variant(_WORKER_SPLIT.train, regime, seed)
    te_snaps = _graph_variant(_WORKER_SPLIT.test, regime, seed)
    tr_b, _ = _build_batch_and_lookup(_WORKER_DATA, tr_snaps, fam)
    te_b, _ = _build_batch_and_lookup(_WORKER_DATA, te_snaps, fam)

    model = GraphSAGEBinaryStrict(
        seed=seed,
        epochs=epochs,
        hidden_channels=hidden,
        num_layers=num_layers,
        direction=direction,
        scaler_scope="all_train_nodes",
    )
    model.fit(tr_b, CUTOFF, all_node_raw_lookup=tr_lookup)
    n_params = model.count_parameters()
    all_node_probs = model.predict_all_nodes_proba(te_b.graphs, all_node_raw_lookup=te_lookup)

    probs_lab = np.asarray([all_node_probs[str(nid)] for nid in te_b.node_ids], dtype=float)
    probs_all = np.asarray([all_node_probs[nid] for nid in _WORKER_ALL_TEST_META["node_ids"]], dtype=float)

    met = binary_risk_metrics(te_b.labels, probs_lab, threshold=0.5, capacities=CAPACITIES)
    fs_met = full_stream_queue_metrics(
        _WORKER_ALL_TEST_META["labels_full"], probs_all, capacities=CAPACITIES, threshold=0.5
    )
    dt = time.perf_counter() - t0
    config_id = f"GraphSAGE_{num_layers}L_{direction}"

    row = {
        "model": config_id,
        "num_layers": int(num_layers),
        "direction": direction,
        "feature_family": fam,
        "n_features": int(tr_b.raw.shape[1]),
        "control": "base",
        "graph_regime": regime,
        "evaluation_regime": "static_chronological",
        "seed": int(seed),
        "epochs": int(epochs),
        "hidden_channels": int(hidden),
        "n_params": int(n_params),
        "elapsed_sec": round(dt, 2),
        **met,
    }
    ts_rows = [
        {
            "model": config_id,
            "num_layers": int(num_layers),
            "direction": direction,
            "feature_family": fam,
            "control": "base",
            "graph_regime": regime,
            "seed": int(seed),
            **r,
        }
        for r in per_timestep_risk_metrics(te_b.timestamps, te_b.labels, probs_lab, threshold=0.5, capacities=CAPACITIES)
    ]
    fs_row = {
        "model": config_id,
        "num_layers": int(num_layers),
        "direction": direction,
        "feature_family": fam,
        "graph_regime": regime,
        "evaluation_regime": "static_chronological",
        "seed": int(seed),
        **fs_met,
    }
    fs_ts_rows = []
    if regime == "none":
        for r in per_timestep_full_stream_queue_metrics(
            _WORKER_ALL_TEST_META["timestamps"],
            _WORKER_ALL_TEST_META["labels_full"],
            probs_all,
            capacities=CAPACITIES,
            threshold=0.5,
        ):
            fs_ts_rows.append({
                "model": config_id,
                "num_layers": int(num_layers),
                "direction": direction,
                "feature_family": fam,
                "graph_regime": regime,
                "seed": int(seed),
                **r,
            })

    prob_fname = f"{fam}__{num_layers}L_{direction}__{regime}__seed{seed}.npy"
    del model, tr_b, te_b, tr_snaps, te_snaps
    gc.collect()
    return {
        "row": row,
        "ts_rows": ts_rows,
        "fs_row": fs_row,
        "fs_ts_rows": fs_ts_rows,
        "prob_fname": prob_fname,
        "probs_lab": probs_lab.astype(np.float32),
    }


def _append_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    write_hdr = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if write_hdr:
            w.writeheader()
        w.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PROBS_DIR.mkdir(parents=True, exist_ok=True)

    data = EllipticAdapter("data/raw/elliptic", cutoff=CUTOFF, verify_canonical_counts=True).load()
    split = chronological_split(data.snapshots, CUTOFF)
    assert_no_temporal_leakage(
        split,
        normalisation_node_ids=[node for snap in split.train for node in snap.graph.nodes],
    )
    del data, split
    gc.collect()

    per_seed_csv = OUTPUT_DIR / "graphsage_v2_per_seed.csv"
    per_ts_csv = OUTPUT_DIR / "graphsage_v2_per_timestep.csv"
    fs_csv = OUTPUT_DIR / "full_stream_graphsage_per_seed.csv"
    fs_ts_csv = OUTPUT_DIR / "full_stream_graphsage_per_timestep.csv"

    completed: set[tuple[str, int, str, str, int]] = set()
    if per_seed_csv.exists():
        prev = pd.read_csv(per_seed_csv)
        for r in prev.itertuples(index=False):
            completed.add((str(r.feature_family), int(r.num_layers), str(r.direction), str(r.graph_regime), int(r.seed)))
        print(f"Resuming GraphSAGE v2 audit: {len(completed)} runs already completed.", flush=True)

    jobs = [
        (fam, layers, direction, regime, int(seed), int(args.epochs), int(args.hidden))
        for (fam, layers, direction, regime) in DEFAULT_CONFIGS
        for seed in args.seeds
        if (fam, layers, direction, regime, int(seed)) not in completed
    ]
    total_runs = len(DEFAULT_CONFIGS) * len(args.seeds)
    done = len(completed)
    print(f"Dispatching {len(jobs)} pending GraphSAGE v2 jobs (hidden={args.hidden}, epochs={args.epochs}, workers={args.workers})...", flush=True)

    if not jobs:
        print("All requested GraphSAGE v2 jobs already complete.")
        return

    t_start = time.perf_counter()
    families = sorted({c[0] for c in DEFAULT_CONFIGS})
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(families,),
    ) as pool:
        futs = {pool.submit(_run_one_job, job): job for job in jobs}
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            done += 1
            np.save(PROBS_DIR / res["prob_fname"], res["probs_lab"])
            _append_csv(per_seed_csv, [res["row"]])
            _append_csv(per_ts_csv, res["ts_rows"])
            _append_csv(fs_csv, [res["fs_row"]])
            _append_csv(fs_ts_csv, res["fs_ts_rows"])
            r = res["row"]
            fs = res["fs_row"]
            print(
                f"[{done:3d}/{total_runs}] {r['model']:25s} {r['feature_family']:5s} {r['graph_regime']:17s} "
                f"s={r['seed']:3d} | {r['elapsed_sec']:5.1f}s | AP={r['ap']:.4f} F1={r['f1']:.4f} "
                f"FS-unk5%={fs['unknown_share_5pct']:.3f} FS-Plb5%={fs['prec_lb_5pct']:.3f}",
                flush=True,
            )

    print(f"GraphSAGE v2 audit finished in {(time.perf_counter()-t_start)/60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
