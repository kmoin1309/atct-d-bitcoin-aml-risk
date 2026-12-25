"""QRD 2027 Stage 3: Parallel, Checkpointed, Resumable 10-seed Tabular Audit, Topology Controls, and DDM Simulation.

Evaluates on frozen chronological split (train t<=34, test t=35..49):
  1. Feature-family matrix: {LogisticRegression, RandomForest, MLP} x {local (93), agg (72), full (165)} x 10 seeds
  2. Macro-context / topology controls on full (165) features across LR, RF, MLP x 10 seeds:
       - base (165 raw)
       - base_plus_timestep (165 + scalar timestep)
       - base_plus_topo_unadj (165 + unadjusted Granger descriptors from Stage 1)
       - base_plus_topo_all55 (165 + all 55 snapshot descriptors)
       - base_plus_random_context (165 + same-dim random snapshot-constant vectors)
  3. Secondary prequential online delayed-label simulation: AdaptiveRFDrift (DDM) x 10 seeds

Pins BLAS/OpenMP/Accelerate to 1 thread per worker to avoid macOS thread contention,
and checkpoints every completed seed incrementally to CSV + .npz.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import time
from pathlib import Path

# Pin single-threaded BLAS/Accelerate before importing numpy/sklearn
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd

from atct.adapters.elliptic import EllipticAdapter
from atct.baselines import (
    AdaptiveRFDrift,
    LogisticRegressionBaseline,
    MLPBaseline,
    NodeBatch,
    RawFeatureRandomForest,
    select_feature_family,
)
from atct.metrics import binary_risk_metrics, per_timestep_risk_metrics
from atct.protocol import assert_no_temporal_leakage, chronological_split

OUTPUT_DIR = Path("results/qrd2027")
SEED_PROBS_DIR = OUTPUT_DIR / "tabular_seed_probs"
CUTOFF = 34
SEEDS = [7, 19, 31, 43, 59, 71, 83, 97, 109, 127]
CAPACITIES = (0.01, 0.02, 0.05)

_W_DATA = None
_W_SPLIT = None
_W_TOPO_BY_T: dict[int, np.ndarray] = {}
_W_UNADJ_IDX: list[int] = []
_W_FROZEN: dict = {}


def _apply_platt(probs: np.ndarray, coef: float, intercept: float) -> np.ndarray:
    clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    logits = np.log(clipped / (1.0 - clipped))
    z = np.clip(coef * logits + intercept, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def _make_batch(data, snapshots, topo_by_t: dict[int, np.ndarray], extra_fn=None, family: str = "full") -> NodeBatch:
    rows = []
    for snap in snapshots:
        for node in sorted(snap.graph.nodes(), key=str):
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
    if extra_fn is not None:
        raw = np.hstack((raw, extra_fn(timestamps)))
    topo = np.vstack([topo_by_t[int(t)] for t in timestamps])
    graphs = {int(s.timestamp): s.graph for s in snapshots}
    return NodeBatch(node_ids, timestamps, raw, topo, labels, graphs)


def _build_model(model_name: str, frozen: dict, seed: int):
    spec = frozen["models"][model_name]
    if model_name == "LogisticRegression":
        return LogisticRegressionBaseline(C=float(spec["param_value"]), max_iter=1000, seed=seed)
    if model_name == "RandomForest":
        m = RawFeatureRandomForest(trees=300, seed=seed)
        m.model.set_params(min_samples_leaf=int(spec["param_value"]))
        return m
    if model_name == "MLP":
        return MLPBaseline(hidden_layer_sizes=(128, 64), alpha=float(spec["param_value"]), max_iter=150, seed=seed)
    raise ValueError(f"unknown model: {model_name}")


def _init_worker() -> None:
    global _W_DATA, _W_SPLIT, _W_TOPO_BY_T, _W_UNADJ_IDX, _W_FROZEN
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    _W_FROZEN = json.loads((OUTPUT_DIR / "frozen_hyperparams.json").read_text())
    topo_cache = np.load(OUTPUT_DIR / "topology_cache.npz", allow_pickle=True)
    topo_ts = topo_cache["timesteps"]
    topo_mat = topo_cache["topology"]
    topo_names = list(topo_cache["feature_names"])
    _W_TOPO_BY_T = {int(t): topo_mat[i] for i, t in enumerate(topo_ts)}
    granger_df = pd.read_csv(OUTPUT_DIR / "granger_screening_full.csv")
    unadj_names = granger_df.loc[granger_df["selected_unadjusted"], "feature"].tolist()
    _W_UNADJ_IDX = [topo_names.index(name) for name in unadj_names]
    _W_DATA = EllipticAdapter("data/raw/elliptic", cutoff=CUTOFF, verify_canonical_counts=True).load()
    _W_SPLIT = chronological_split(_W_DATA.snapshots, CUTOFF)


def _run_seed(seed: int) -> dict:
    t0 = time.perf_counter()
    tab_rows, tab_ts_rows, ctrl_rows = [], [], []
    probs_out: dict[str, np.ndarray] = {}

    full_base_cache: dict[str, tuple[dict, np.ndarray]] = {}
    for family in ("local", "agg", "full"):
        tr_b = _make_batch(_W_DATA, _W_SPLIT.train, _W_TOPO_BY_T, family=family)
        te_b = _make_batch(_W_DATA, _W_SPLIT.test, _W_TOPO_BY_T, family=family)
        for model_name in ("LogisticRegression", "RandomForest", "MLP"):
            spec = _W_FROZEN["models"][model_name]
            m = _build_model(model_name, _W_FROZEN, seed).fit(tr_b, CUTOFF)
            probs = m.predict_proba(te_b)
            probs_out[f"{model_name}__{family}__base"] = probs.astype(np.float32)

            met = binary_risk_metrics(te_b.labels, probs, threshold=0.5, capacities=CAPACITIES)
            met_thr = binary_risk_metrics(te_b.labels, probs, threshold=float(spec["oof_best_threshold"]), capacities=CAPACITIES)
            cal_probs = _apply_platt(probs, float(spec["platt_coef"]), float(spec["platt_intercept"]))
            met_cal = binary_risk_metrics(te_b.labels, cal_probs, threshold=0.5, capacities=CAPACITIES)

            if family == "full":
                full_base_cache[model_name] = (met, probs)

            tab_rows.append({
                "model": model_name,
                "feature_family": family,
                "n_features": int(tr_b.raw.shape[1]),
                "control": "base",
                "graph_regime": "none",
                "evaluation_regime": "static_held_out",
                "seed": int(seed),
                **met,
                "f1_val_threshold": met_thr["f1"],
                "precision_val_threshold": met_thr["precision"],
                "recall_val_threshold": met_thr["recall"],
                "brier_platt": met_cal["brier"],
                "ece_platt": met_cal["ece"],
            })
            for r in per_timestep_risk_metrics(te_b.timestamps, te_b.labels, probs, threshold=0.5, capacities=CAPACITIES):
                tab_ts_rows.append({
                    "model": model_name,
                    "feature_family": family,
                    "control": "base",
                    "graph_regime": "none",
                    "seed": int(seed),
                    **r,
                })
    print(f"    [seed={seed}] Part 1 (feature families) done at {time.perf_counter()-t0:.1f}s", flush=True)

    # Part 2: Macro-context & topology controls on full features
    rng = np.random.default_rng(10_000 + seed)
    rand_dim = max(len(_W_UNADJ_IDX), 1)
    rand_by_t = {int(t): rng.normal(0.0, 1.0, size=rand_dim) for t in range(1, 50)}

    for model_name in ("LogisticRegression", "RandomForest", "MLP"):
        ctrl_rows.append({
            "model": model_name,
            "feature_family": "full",
            "control": "base",
            "n_features": 165,
            "seed": int(seed),
            **full_base_cache[model_name][0],
        })

    control_fns = {
        "base_plus_timestep": lambda ts: ts.reshape(-1, 1).astype(float),
        "base_plus_topo_unadj": lambda ts: np.vstack([_W_TOPO_BY_T[int(t)][_W_UNADJ_IDX] for t in ts]),
        "base_plus_topo_all55": lambda ts: np.vstack([_W_TOPO_BY_T[int(t)] for t in ts]),
        "base_plus_random_context": lambda ts, rbt=rand_by_t: np.vstack([rbt[int(t)] for t in ts]),
    }
    for ctrl_name, extra_fn in control_fns.items():
        tr_c = _make_batch(_W_DATA, _W_SPLIT.train, _W_TOPO_BY_T, extra_fn=extra_fn, family="full")
        te_c = _make_batch(_W_DATA, _W_SPLIT.test, _W_TOPO_BY_T, extra_fn=extra_fn, family="full")
        for model_name in ("LogisticRegression", "RandomForest", "MLP"):
            m = _build_model(model_name, _W_FROZEN, seed).fit(tr_c, CUTOFF)
            probs = m.predict_proba(te_c)
            met = binary_risk_metrics(te_c.labels, probs, threshold=0.5, capacities=CAPACITIES)
            ctrl_rows.append({
                "model": model_name,
                "feature_family": "full",
                "control": ctrl_name,
                "n_features": int(tr_c.raw.shape[1]),
                "seed": int(seed),
                **met,
            })
    print(f"    [seed={seed}] Part 2 (topology controls) done at {time.perf_counter()-t0:.1f}s", flush=True)

    # Part 3: Secondary prequential DDM simulation
    tr_full = _make_batch(_W_DATA, _W_SPLIT.train, _W_TOPO_BY_T, family="full")
    te_full = _make_batch(_W_DATA, _W_SPLIT.test, _W_TOPO_BY_T, family="full")
    rf_leaf = int(_W_FROZEN["models"]["RandomForest"]["param_value"])
    ddm = AdaptiveRFDrift(trees=300, seed=seed, retrain_window=5000)
    ddm.model.set_params(min_samples_leaf=rf_leaf)
    ddm.fit(tr_full, CUTOFF)
    _, ddm_probs = ddm.predict_stream_proba(te_full)
    probs_out["AdaptiveRFDrift_DDM__full__prequential"] = ddm_probs.astype(np.float32)
    ddm_met = binary_risk_metrics(te_full.labels, ddm_probs, threshold=0.5, capacities=CAPACITIES)
    ddm_row = {
        "model": "AdaptiveRFDrift_DDM",
        "feature_family": "full",
        "evaluation_regime": "prequential_delayed_label",
        "seed": int(seed),
        "n_drift_events": len(ddm.drift_events),
        "drift_events": ";".join(map(str, ddm.drift_events)),
        **ddm_met,
    }
    ddm_ts_rows = [
        {"model": "AdaptiveRFDrift_DDM", "seed": int(seed), **r}
        for r in per_timestep_risk_metrics(te_full.timestamps, te_full.labels, ddm_probs, threshold=0.5, capacities=CAPACITIES)
    ]
    print(f"    [seed={seed}] Part 3 (DDM prequential) done at {time.perf_counter()-t0:.1f}s", flush=True)

    return {
        "seed": seed,
        "elapsed": round(time.perf_counter() - t0, 1),
        "tab_rows": tab_rows,
        "tab_ts_rows": tab_ts_rows,
        "ctrl_rows": ctrl_rows,
        "ddm_row": ddm_row,
        "ddm_ts_rows": ddm_ts_rows,
        "probs": probs_out,
        "test_timestamps": te_full.timestamps,
        "test_labels": te_full.labels,
    }


def _append_df(path: Path, df: pd.DataFrame) -> None:
    write_hdr = not path.exists()
    df.to_csv(path, mode="a", header=write_hdr, index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    t0 = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SEED_PROBS_DIR.mkdir(parents=True, exist_ok=True)

    data = EllipticAdapter("data/raw/elliptic", cutoff=CUTOFF, verify_canonical_counts=True).load()
    split = chronological_split(data.snapshots, CUTOFF)
    assert_no_temporal_leakage(
        split,
        normalisation_node_ids=[node for snap in split.train for node in snap.graph.nodes],
    )
    del data, split

    tab_csv = OUTPUT_DIR / "tabular_per_seed.csv"
    tab_ts_csv = OUTPUT_DIR / "tabular_per_timestep.csv"
    ctrl_csv = OUTPUT_DIR / "topology_controls_per_seed.csv"
    ddm_csv = OUTPUT_DIR / "ddm_prequential_per_seed.csv"
    ddm_ts_csv = OUTPUT_DIR / "ddm_prequential_per_timestep.csv"

    done_seeds: set[int] = set()
    if ddm_csv.exists():
        done_seeds = set(pd.read_csv(ddm_csv)["seed"].astype(int).tolist())
        print(f"Resuming Stage 3: {len(done_seeds)} seeds already completed: {sorted(done_seeds)}", flush=True)

    pending = [s for s in SEEDS if s not in done_seeds]
    print(f"Running Stage 3 for {len(pending)} pending seeds with {args.workers} single-threaded workers...", flush=True)

    if pending:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
            futs = {pool.submit(_run_seed, s): s for s in pending}
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                s = res["seed"]
                _append_df(tab_csv, pd.DataFrame(res["tab_rows"]))
                _append_df(tab_ts_csv, pd.DataFrame(res["tab_ts_rows"]))
                _append_df(ctrl_csv, pd.DataFrame(res["ctrl_rows"]))
                _append_df(ddm_csv, pd.DataFrame([res["ddm_row"]]))
                _append_df(ddm_ts_csv, pd.DataFrame(res["ddm_ts_rows"]))
                np.savez_compressed(
                    SEED_PROBS_DIR / f"seed_{s}.npz",
                    timestamps=res["test_timestamps"],
                    labels=res["test_labels"],
                    **res["probs"],
                )
                done_seeds.add(s)
                print(f"  [{len(done_seeds)}/{len(SEEDS)}] seed={s} checkpointed ({res['elapsed']}s)", flush=True)

    # Combine per-seed probability archives into tabular_mean_probs.npz
    prob_accum: dict[str, np.ndarray] = {}
    ts_ref, y_ref = None, None
    for s in SEEDS:
        npz = np.load(SEED_PROBS_DIR / f"seed_{s}.npz")
        if ts_ref is None:
            ts_ref, y_ref = npz["timestamps"], npz["labels"]
        for k in npz.files:
            if k in {"timestamps", "labels"}:
                continue
            arr = npz[k].astype(float)
            prob_accum[k] = arr if k not in prob_accum else prob_accum[k] + arr
    mean_probs = {k: v / float(len(SEEDS)) for k, v in prob_accum.items()}
    np.savez_compressed(OUTPUT_DIR / "tabular_mean_probs.npz", timestamps=ts_ref, labels=y_ref, **mean_probs)

    tab_df = pd.read_csv(tab_csv)
    ctrl_df = pd.read_csv(ctrl_csv)
    print(f"\nStage 3 completed in {(time.perf_counter() - t0)/60.0:.2f} min.", flush=True)
    print("\nFeature-family means:")
    print(tab_df.groupby(["model", "feature_family"])[["ap", "recall_at_5pct", "brier", "f1"]].mean().round(4))
    print("\nTopology control means:")
    print(ctrl_df.groupby(["model", "control"])[["ap", "recall_at_5pct", "brier", "f1"]].mean().round(4))


if __name__ == "__main__":
    main()
