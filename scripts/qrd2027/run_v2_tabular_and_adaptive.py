"""QRD 2027 v2 Stage 3: Tabular Feature Families (with HistGBDT), Macro-Context Controls,
Adaptive RF Controls (with Label-Delay Sensitivity), and Full-Stream (N=67,504) Queue Audit.

Preserves all v1 outputs in results/qrd2027/ untouched; writes exclusively to results/qrd2027_v2/.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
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
from atct.baselines import (
    AdaptiveRFDrift,
    ExpandingWindowRF,
    HistGradientBoostingBaseline,
    LogisticRegressionBaseline,
    MLPBaseline,
    NodeBatch,
    RawFeatureRandomForest,
    SlidingWindowRF,
    WarmStartDDMRF,
    select_feature_family,
)
from atct.metrics import (
    binary_risk_metrics,
    full_stream_queue_metrics,
    per_timestep_full_stream_queue_metrics,
    per_timestep_risk_metrics,
)
from atct.protocol import assert_no_temporal_leakage, chronological_split

OUTPUT_DIR = Path("results/qrd2027_v2")
SEED_PROBS_DIR = OUTPUT_DIR / "tabular_seed_probs"
CUTOFF = 34
SEEDS = [7, 19, 31, 43, 59, 71, 83, 97, 109, 127]
CAPACITIES = (0.01, 0.02, 0.05, 0.10)

_W_DATA = None
_W_SPLIT = None
_W_FROZEN: dict = {}
_W_DAG_BY_T: dict[int, np.ndarray] = {}
_W_DAG_NONCONST_IDX: list[int] = []
_W_DAG_SIZEFREE_IDX: list[int] = []
_W_LEG55_BY_T: dict[int, np.ndarray] = {}
_W_LEG_UNADJ_IDX: list[int] = []
_W_ALL_TEST_META: dict = {}


def _apply_platt(probs: np.ndarray, coef: float, intercept: float) -> np.ndarray:
    clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    logits = np.log(clipped / (1.0 - clipped))
    z = np.clip(coef * logits + intercept, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def _make_labeled_batch(data, snapshots, extra_fn=None, family: str = "full") -> NodeBatch:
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
    topo = np.zeros((len(rows), 0), dtype=float)
    graphs = {int(s.timestamp): s.graph for s in snapshots}
    return NodeBatch(node_ids, timestamps, raw, topo, labels, graphs)


def _build_all_test_arrays(data, test_snapshots) -> dict:
    """Build deterministic arrays over ALL 67,504 test transactions (0=licit, 1=illicit, -1=unknown)."""
    rows = []
    for snap in test_snapshots:
        t = int(snap.timestamp)
        for node in sorted(snap.graph.nodes(), key=str):
            attrs = snap.graph.nodes[node]
            if int(attrs.get("timestep", t)) != t:
                continue
            lbl = data.labels.get(str(node), np.nan)
            y_val = -1 if np.isnan(lbl) else int(lbl)
            rows.append((str(node), t, y_val))
    node_ids = np.asarray([r[0] for r in rows])
    timestamps = np.asarray([r[1] for r in rows], dtype=int)
    labels_full = np.asarray([r[2] for r in rows], dtype=int)
    raw_full = data.raw_features.loc[node_ids].to_numpy(dtype=float)
    raw_by_family = {
        fam: select_feature_family(raw_full, fam) for fam in ("local", "agg", "full")
    }
    raw_full_by_t = {
        int(t): raw_by_family["full"][timestamps == t] for t in sorted(np.unique(timestamps))
    }
    return {
        "node_ids": node_ids,
        "timestamps": timestamps,
        "labels_full": labels_full,
        "raw_by_family": raw_by_family,
        "raw_full_by_t": raw_full_by_t,
    }


def _build_model(model_name: str, family: str, frozen: dict, seed: int):
    spec = frozen["by_feature_family"][family][model_name]
    pval = spec["param_value"]
    if model_name == "LogisticRegression":
        return LogisticRegressionBaseline(C=float(pval), max_iter=1000, seed=seed)
    if model_name == "RandomForest":
        m = RawFeatureRandomForest(trees=300, seed=seed)
        m.model.set_params(min_samples_leaf=int(pval))
        return m
    if model_name == "HistGradientBoosting":
        return HistGradientBoostingBaseline(
            max_leaf_nodes=int(pval["max_leaf_nodes"]),
            l2_regularization=float(pval["l2_regularization"]),
            learning_rate=0.05,
            max_iter=200,
            seed=seed,
        )
    if model_name == "MLP":
        return MLPBaseline(hidden_layer_sizes=(128, 64), alpha=float(pval), max_iter=150, seed=seed)
    raise ValueError(f"unknown model: {model_name}")


def _predict_proba_raw(model, raw_arr: np.ndarray) -> np.ndarray:
    if isinstance(model, HistGradientBoostingBaseline):
        return model.predict_proba_array(raw_arr)
    return model.model.predict_proba(model.scaler.transform(raw_arr))[:, 1].astype(float)


def _model_complexity(model) -> int:
    if isinstance(model, LogisticRegressionBaseline):
        return int(model.model.coef_.size + model.model.intercept_.size)
    if isinstance(model, MLPBaseline):
        return int(sum(w.size for w in model.model.coefs_) + sum(b.size for b in model.model.intercepts_))
    if isinstance(model, RawFeatureRandomForest):
        return int(sum(est.tree_.node_count for est in model.model.estimators_))
    if isinstance(model, HistGradientBoostingBaseline):
        return int(sum(pred[0].nodes.shape[0] for pred in model.model._predictors))
    return 0


def _init_worker() -> None:
    global _W_DATA, _W_SPLIT, _W_FROZEN, _W_DAG_BY_T, _W_DAG_NONCONST_IDX, _W_DAG_SIZEFREE_IDX
    global _W_LEG55_BY_T, _W_LEG_UNADJ_IDX, _W_ALL_TEST_META
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

    _W_FROZEN = json.loads((OUTPUT_DIR / "frozen_hyperparams_v2.json").read_text())
    cache = np.load(OUTPUT_DIR / "dag_topology_cache.npz", allow_pickle=True)
    ts = cache["timesteps"]
    dag_mat = cache["dag_invariants"]
    dag_names = [str(x) for x in cache["dag_feature_names"]]
    leg_mat = cache["legacy55"]
    leg_names = [str(x) for x in cache["legacy55_feature_names"]]

    _W_DAG_BY_T = {int(t): dag_mat[i] for i, t in enumerate(ts)}
    _W_LEG55_BY_T = {int(t): leg_mat[i] for i, t in enumerate(ts)}

    dag_g = pd.read_csv(OUTPUT_DIR / "granger_dag_invariants_full.csv")
    nonconst_names = dag_g.loc[dag_g["testable"], "feature"].tolist()
    _W_DAG_NONCONST_IDX = [dag_names.index(n) for n in nonconst_names]
    _W_DAG_SIZEFREE_IDX = [dag_names.index(n) for n in nonconst_names if n != "wcc_ratio"]

    leg_g = pd.read_csv(OUTPUT_DIR / "granger_legacy55_full.csv")
    unadj_names = leg_g.loc[leg_g["selected_unadjusted"], "feature"].tolist()
    _W_LEG_UNADJ_IDX = [leg_names.index(n) for n in unadj_names]

    _W_DATA = EllipticAdapter("data/raw/elliptic", cutoff=CUTOFF, verify_canonical_counts=True).load()
    _W_SPLIT = chronological_split(_W_DATA.snapshots, CUTOFF)
    _W_ALL_TEST_META = _build_all_test_arrays(_W_DATA, _W_SPLIT.test)


def _run_seed(seed: int) -> dict:
    t0 = time.perf_counter()
    tab_rows, tab_ts_rows, ctrl_rows = [], [], []
    fs_rows, fs_ts_rows = [], []
    adapt_rows, adapt_ts_rows = [], []
    probs_lab_out: dict[str, np.ndarray] = {}
    probs_full_out: dict[str, np.ndarray] = {}

    ts_all = _W_ALL_TEST_META["timestamps"]
    y_all = _W_ALL_TEST_META["labels_full"]
    full_base_cache: dict[str, dict] = {}

    # ------------------------------------------------------------------
    # Part 1: Feature-family matrix (LR, RF, HistGBDT, MLP x local/agg/full)
    # ------------------------------------------------------------------
    for family in ("local", "agg", "full"):
        tr_b = _make_labeled_batch(_W_DATA, _W_SPLIT.train, family=family)
        te_b = _make_labeled_batch(_W_DATA, _W_SPLIT.test, family=family)
        raw_all_fam = _W_ALL_TEST_META["raw_by_family"][family]

        for model_name in ("LogisticRegression", "RandomForest", "HistGradientBoosting", "MLP"):
            spec = _W_FROZEN["by_feature_family"][family][model_name]
            t_fit = time.perf_counter()
            m = _build_model(model_name, family, _W_FROZEN, seed).fit(tr_b, CUTOFF)
            fit_sec = time.perf_counter() - t_fit
            complexity = _model_complexity(m)

            probs_lab = m.predict_proba(te_b)
            probs_all = _predict_proba_raw(m, raw_all_fam)

            probs_lab_out[f"{model_name}__{family}__base"] = probs_lab.astype(np.float32)
            probs_full_out[f"{model_name}__{family}__base"] = probs_all.astype(np.float32)

            met = binary_risk_metrics(te_b.labels, probs_lab, threshold=0.5, capacities=CAPACITIES)
            met_thr = binary_risk_metrics(te_b.labels, probs_lab, threshold=float(spec["oof_best_threshold"]), capacities=CAPACITIES)
            cal_probs = _apply_platt(probs_lab, float(spec["platt_coef"]), float(spec["platt_intercept"]))
            met_cal = binary_risk_metrics(te_b.labels, cal_probs, threshold=0.5, capacities=CAPACITIES)

            if family == "full":
                full_base_cache[model_name] = met

            tab_rows.append({
                "model": model_name,
                "feature_family": family,
                "n_features": int(tr_b.raw.shape[1]),
                "control": "base",
                "graph_regime": "none",
                "evaluation_regime": "static_chronological",
                "seed": int(seed),
                "fit_sec": round(fit_sec, 3),
                "complexity_params_or_nodes": int(complexity),
                "oof_best_threshold": float(spec["oof_best_threshold"]),
                **met,
                "f1_val_threshold": met_thr["f1"],
                "precision_val_threshold": met_thr["precision"],
                "recall_val_threshold": met_thr["recall"],
                "brier_platt": met_cal["brier"],
                "ece_platt": met_cal["ece"],
            })
            for r in per_timestep_risk_metrics(te_b.timestamps, te_b.labels, probs_lab, threshold=0.5, capacities=CAPACITIES):
                tab_ts_rows.append({
                    "model": model_name,
                    "feature_family": family,
                    "control": "base",
                    "graph_regime": "none",
                    "seed": int(seed),
                    **r,
                })

            # Full-stream (N=67,504) pooled & sequential per-window queue bounds
            fs_pooled = full_stream_queue_metrics(y_all, probs_all, capacities=CAPACITIES, threshold=0.5)
            fs_rows.append({
                "model": model_name,
                "feature_family": family,
                "control": "base",
                "evaluation_regime": "static_chronological",
                "seed": int(seed),
                **fs_pooled,
            })
            for r in per_timestep_full_stream_queue_metrics(ts_all, y_all, probs_all, capacities=CAPACITIES, threshold=0.5):
                fs_ts_rows.append({
                    "model": model_name,
                    "feature_family": family,
                    "control": "base",
                    "evaluation_regime": "static_chronological",
                    "seed": int(seed),
                    **r,
                })

    print(f"    [seed={seed}] Part 1 (4 tabular models x 3 families + full-stream) done at {time.perf_counter()-t0:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # Part 2: Macro-context & topology controls on full features (4 models)
    # ------------------------------------------------------------------
    rng = np.random.default_rng(10_000 + seed)
    rand_dim = len(_W_DAG_NONCONST_IDX)  # 12 dims matching non-constant DAG invariants
    rand_by_t = {int(t): rng.normal(0.0, 1.0, size=rand_dim) for t in range(1, 50)}

    for model_name in ("LogisticRegression", "RandomForest", "HistGradientBoosting", "MLP"):
        ctrl_rows.append({
            "model": model_name,
            "feature_family": "full",
            "control": "base",
            "n_features": 165,
            "seed": int(seed),
            **full_base_cache[model_name],
        })

    control_fns = {
        "base_plus_timestep": lambda ts_v: ts_v.reshape(-1, 1).astype(float),
        "base_plus_dag_invariants": lambda ts_v: np.vstack([_W_DAG_BY_T[int(t)][_W_DAG_NONCONST_IDX] for t in ts_v]),
        "base_plus_dag_size_free": lambda ts_v: np.vstack([_W_DAG_BY_T[int(t)][_W_DAG_SIZEFREE_IDX] for t in ts_v]),
        "base_plus_topo_unadj": lambda ts_v: np.vstack([_W_LEG55_BY_T[int(t)][_W_LEG_UNADJ_IDX] for t in ts_v]),
        "base_plus_topo_all55": lambda ts_v: np.vstack([_W_LEG55_BY_T[int(t)] for t in ts_v]),
        "base_plus_random_context": lambda ts_v, rbt=rand_by_t: np.vstack([rbt[int(t)] for t in ts_v]),
    }
    for ctrl_name, extra_fn in control_fns.items():
        tr_c = _make_labeled_batch(_W_DATA, _W_SPLIT.train, extra_fn=extra_fn, family="full")
        te_c = _make_labeled_batch(_W_DATA, _W_SPLIT.test, extra_fn=extra_fn, family="full")
        for model_name in ("LogisticRegression", "RandomForest", "HistGradientBoosting", "MLP"):
            m = _build_model(model_name, "full", _W_FROZEN, seed).fit(tr_c, CUTOFF)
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
    print(f"    [seed={seed}] Part 2 (macro-context controls incl. DAG invariants & HGB) done at {time.perf_counter()-t0:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # Part 3: Adaptive RF Controls (Sliding, Expanding, WarmStart DDM, Legacy DDM)
    #         across label delays delta in {1, 2, 4}
    # ------------------------------------------------------------------
    tr_full = _make_labeled_batch(_W_DATA, _W_SPLIT.train, family="full")
    te_full = _make_labeled_batch(_W_DATA, _W_SPLIT.test, family="full")
    rf_spec = _W_FROZEN["by_feature_family"]["full"]["RandomForest"]
    rf_leaf = int(rf_spec["param_value"])
    rf_oof_err = float(rf_spec["oof_error_rate_at_0p5"])
    rf_oof_thr = float(rf_spec["oof_best_threshold"])
    raw_full_by_t = _W_ALL_TEST_META["raw_full_by_t"]
    unique_test_ts = sorted(raw_full_by_t.keys())

    def _concat_full_probs(p_by_t: dict[int, np.ndarray]) -> np.ndarray:
        out = np.zeros(len(ts_all), dtype=float)
        for t in unique_test_ts:
            out[ts_all == t] = p_by_t[t]
        return out

    adaptive_specs = []
    for delay in (1, 2, 4):
        adaptive_specs.extend([
            (f"SlidingWindowRF_d{delay}", "SlidingWindowRF", delay, SlidingWindowRF(trees=300, seed=seed, min_samples_leaf=rf_leaf, retrain_window=5000, label_delay=delay)),
            (f"ExpandingWindowRF_d{delay}", "ExpandingWindowRF", delay, ExpandingWindowRF(trees=300, seed=seed, min_samples_leaf=rf_leaf, label_delay=delay)),
            (f"DDM_WarmStart_RF_d{delay}", "DDM_WarmStart_RF", delay, WarmStartDDMRF(trees=300, seed=seed, min_samples_leaf=rf_leaf, retrain_window=5000, label_delay=delay, baseline_error_rate=rf_oof_err, baseline_n=200)),
        ])

    for tag, variant_name, delay, model in adaptive_specs:
        t_a = time.perf_counter()
        model.fit(tr_full, CUTOFF)
        _, p_lab, p_full_by_t = model.predict_stream_proba(te_full, full_stream_raw_by_t=raw_full_by_t)
        a_sec = time.perf_counter() - t_a
        p_full = _concat_full_probs(p_full_by_t)

        if delay == 1:
            probs_lab_out[f"{tag}__full__prequential"] = p_lab.astype(np.float32)
            probs_full_out[f"{tag}__full__prequential"] = p_full.astype(np.float32)

        met = binary_risk_metrics(te_full.labels, p_lab, threshold=0.5, capacities=CAPACITIES)
        met_thr = binary_risk_metrics(te_full.labels, p_lab, threshold=rf_oof_thr, capacities=CAPACITIES)
        adapt_rows.append({
            "model": tag,
            "variant": variant_name,
            "label_delay": int(delay),
            "feature_family": "full",
            "evaluation_regime": "prequential_delayed_label",
            "seed": int(seed),
            "elapsed_sec": round(a_sec, 2),
            "n_retrains": len(model.retrain_events),
            "retrain_events": ";".join(map(str, model.retrain_events)),
            **met,
            "f1_val_threshold": met_thr["f1"],
        })
        for r in per_timestep_risk_metrics(te_full.timestamps, te_full.labels, p_lab, threshold=0.5, capacities=CAPACITIES):
            adapt_ts_rows.append({
                "model": tag,
                "variant": variant_name,
                "label_delay": int(delay),
                "seed": int(seed),
                **r,
            })

        # Full-stream queue audit for adaptive controls
        fs_p = full_stream_queue_metrics(y_all, p_full, capacities=CAPACITIES, threshold=0.5)
        fs_rows.append({
            "model": tag,
            "feature_family": "full",
            "control": f"prequential_d{delay}",
            "evaluation_regime": "prequential_delayed_label",
            "seed": int(seed),
            **fs_p,
        })
        if delay == 1:
            for r in per_timestep_full_stream_queue_metrics(ts_all, y_all, p_full, capacities=CAPACITIES, threshold=0.5):
                fs_ts_rows.append({
                    "model": tag,
                    "feature_family": "full",
                    "control": "prequential_d1",
                    "evaluation_regime": "prequential_delayed_label",
                    "seed": int(seed),
                    **r,
                })

    # Also run exact legacy cold-start AdaptiveRFDrift (delay=1) for provenance comparison
    t_leg = time.perf_counter()
    leg_ddm = AdaptiveRFDrift(trees=300, seed=seed, retrain_window=5000)
    leg_ddm.model.set_params(min_samples_leaf=rf_leaf)
    leg_ddm.fit(tr_full, CUTOFF)
    _, leg_p_lab = leg_ddm.predict_stream_proba(te_full)
    leg_met = binary_risk_metrics(te_full.labels, leg_p_lab, threshold=0.5, capacities=CAPACITIES)
    leg_met_thr = binary_risk_metrics(te_full.labels, leg_p_lab, threshold=rf_oof_thr, capacities=CAPACITIES)
    adapt_rows.append({
        "model": "DDM_Uncalibrated_Legacy_RF_d1",
        "variant": "DDM_Uncalibrated_Legacy_RF",
        "label_delay": 1,
        "feature_family": "full",
        "evaluation_regime": "prequential_delayed_label",
        "seed": int(seed),
        "elapsed_sec": round(time.perf_counter() - t_leg, 2),
        "n_retrains": len(leg_ddm.drift_events),
        "retrain_events": ";".join(map(str, leg_ddm.drift_events)),
        **leg_met,
        "f1_val_threshold": leg_met_thr["f1"],
    })
    for r in per_timestep_risk_metrics(te_full.timestamps, te_full.labels, leg_p_lab, threshold=0.5, capacities=CAPACITIES):
        adapt_ts_rows.append({
            "model": "DDM_Uncalibrated_Legacy_RF_d1",
            "variant": "DDM_Uncalibrated_Legacy_RF",
            "label_delay": 1,
            "seed": int(seed),
            **r,
        })

    print(f"    [seed={seed}] Part 3 (adaptive RF controls x delays 1,2,4) done at {time.perf_counter()-t0:.1f}s", flush=True)

    return {
        "seed": seed,
        "elapsed": round(time.perf_counter() - t0, 1),
        "tab_rows": tab_rows,
        "tab_ts_rows": tab_ts_rows,
        "ctrl_rows": ctrl_rows,
        "fs_rows": fs_rows,
        "fs_ts_rows": fs_ts_rows,
        "adapt_rows": adapt_rows,
        "adapt_ts_rows": adapt_ts_rows,
        "probs_lab": probs_lab_out,
        "probs_full": probs_full_out,
        "test_timestamps_lab": te_full.timestamps,
        "test_labels_lab": te_full.labels,
        "test_timestamps_all": ts_all,
        "test_labels_all": y_all,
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
    fs_csv = OUTPUT_DIR / "full_stream_tabular_per_seed.csv"
    fs_ts_csv = OUTPUT_DIR / "full_stream_tabular_per_timestep.csv"
    adapt_csv = OUTPUT_DIR / "adaptive_controls_per_seed.csv"
    adapt_ts_csv = OUTPUT_DIR / "adaptive_controls_per_timestep.csv"

    done_seeds: set[int] = set()
    if adapt_csv.exists():
        done_seeds = set(pd.read_csv(adapt_csv)["seed"].astype(int).tolist())
        print(f"Resuming Stage 3 v2: {len(done_seeds)} seeds complete: {sorted(done_seeds)}", flush=True)

    pending = [s for s in SEEDS if s not in done_seeds]
    print(f"Running Stage 3 v2 for {len(pending)} pending seeds with {args.workers} workers...", flush=True)

    if pending:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
            futs = {pool.submit(_run_seed, s): s for s in pending}
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                s = res["seed"]
                _append_df(tab_csv, pd.DataFrame(res["tab_rows"]))
                _append_df(tab_ts_csv, pd.DataFrame(res["tab_ts_rows"]))
                _append_df(ctrl_csv, pd.DataFrame(res["ctrl_rows"]))
                _append_df(fs_csv, pd.DataFrame(res["fs_rows"]))
                _append_df(fs_ts_csv, pd.DataFrame(res["fs_ts_rows"]))
                _append_df(adapt_csv, pd.DataFrame(res["adapt_rows"]))
                _append_df(adapt_ts_csv, pd.DataFrame(res["adapt_ts_rows"]))
                np.savez_compressed(
                    SEED_PROBS_DIR / f"seed_{s}_labeled.npz",
                    timestamps=res["test_timestamps_lab"],
                    labels=res["test_labels_lab"],
                    **res["probs_lab"],
                )
                done_seeds.add(s)
                print(f"  [{len(done_seeds)}/{len(SEEDS)}] seed={s} checkpointed ({res['elapsed']}s)", flush=True)

    # Combine labeled mean probabilities across all 10 seeds for reliability diagrams
    prob_accum: dict[str, np.ndarray] = {}
    ts_ref, y_ref = None, None
    for s in SEEDS:
        npz = np.load(SEED_PROBS_DIR / f"seed_{s}_labeled.npz")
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
    adapt_df = pd.read_csv(adapt_csv)
    fs_df = pd.read_csv(fs_csv)
    print(f"\nStage 3 v2 finished in {(time.perf_counter()-t0)/60.0:.2f} min.", flush=True)
    print("\nFeature-family means:")
    print(tab_df.groupby(["model", "feature_family"])[["ap", "recall_at_5pct", "brier", "brier_platt", "f1"]].mean().round(4))
    print("\nMacro-context control means:")
    print(ctrl_df.groupby(["model", "control"])[["ap", "recall_at_5pct", "brier", "f1"]].mean().round(4))
    print("\nAdaptive RF controls summary:")
    print(adapt_df.groupby(["variant", "label_delay"])[["n_retrains", "ap", "recall_at_5pct", "brier", "f1"]].mean().round(4))
    print("\nFull-stream (N=67,504) Top-5% queue summary (static full):")
    print(fs_df[fs_df["feature_family"] == "full"].groupby(["model"])[["unknown_share_5pct", "prec_lb_5pct", "prec_ub_5pct", "licit_fp_rate_5pct", "known_recall_5pct"]].mean().round(4))


if __name__ == "__main__":
    main()
