"""QRD 2027 v2 Stage 2: Strict Training-Period (t<=34) Rolling Validation & Pre-Cutoff GraphSAGE Audit.

1. Evaluates 4-fold expanding-window rolling validation strictly within t=1..34 for every
   (model, feature_family) combination across LogisticRegression, RandomForest,
   HistGradientBoosting, and MLP x {local (93), agg (72), full (165)}.
2. Fits model-specific AND feature-family-specific hyperparameters, OOF thresholds, and
   Platt calibration parameters strictly from t<=34 OOF predictions.
3. Computes RandomForest(full) training-period OOF error rate for WarmStartDDMRF calibration.
4. Runs GraphSAGE pre-cutoff Fold-4 (t=1..30 -> 31..34) verification comparing:
     - labeled_only vs. all_train_nodes StandardScaler (with max standardized unlabeled z-score)
     - epochs=120 vs. epochs=200
     - depth (1L, 2L, 3L) and direction (bidirectional, backward, forward, directed_dual) on local.
   Explicitly documented as internal pre-cutoff technical verification (does NOT retroactively
   erase prior exposure to t=35..49 from initial baseline runs and QRD v1).

Outputs under results/qrd2027_v2/:
  - rolling_validation_v2.csv
  - frozen_hyperparams_v2.json
  - graphsage_fold4_validation.json
"""

from __future__ import annotations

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
from sklearn.linear_model import LogisticRegression

from atct.adapters.elliptic import EllipticAdapter
from atct.baselines import (
    GraphSAGEBinaryStrict,
    HistGradientBoostingBaseline,
    LogisticRegressionBaseline,
    MLPBaseline,
    NodeBatch,
    RawFeatureRandomForest,
    select_feature_family,
)
from atct.metrics import binary_risk_metrics
from atct.protocol import rolling_origin_splits
from atct.rewiring import apply_ablation
from atct.types import GraphSnapshot

OUTPUT_DIR = Path("results/qrd2027_v2")
ORIGINS = ((18, 22), (22, 26), (26, 30), (30, 34))
CAPACITIES = (0.01, 0.02, 0.05, 0.10)

_W_DATA = None
_W_FOLDS = None


def _make_batch(data, snapshots, family: str) -> tuple[NodeBatch, dict[str, np.ndarray]]:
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


def _fit_platt(probs: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    cal = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500)
    cal.fit(logits, y)
    return float(cal.coef_[0, 0]), float(cal.intercept_[0])


def _apply_platt(probs: np.ndarray, coef: float, intercept: float) -> np.ndarray:
    clipped = np.clip(probs, 1e-6, 1.0 - 1e-6)
    logits = np.log(clipped / (1.0 - clipped))
    z = np.clip(coef * logits + intercept, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def _init_worker() -> None:
    global _W_DATA, _W_FOLDS
    import torch
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    torch.set_num_threads(1)
    _W_DATA = EllipticAdapter("data/raw/elliptic", cutoff=34, verify_canonical_counts=True).load()
    _W_FOLDS = rolling_origin_splits(_W_DATA.snapshots, origins=ORIGINS)


def _eval_tabular_family(family: str) -> tuple[str, list[dict], dict]:
    t0 = time.perf_counter()
    fold_batches = [(_make_batch(_W_DATA, f.train, family)[0], _make_batch(_W_DATA, f.test, family)[0], f.cutoff) for f in _W_FOLDS]

    grid_specs = [
        ("LogisticRegression", "C", 0.1, lambda seed: LogisticRegressionBaseline(C=0.1, max_iter=1000, seed=seed)),
        ("LogisticRegression", "C", 1.0, lambda seed: LogisticRegressionBaseline(C=1.0, max_iter=1000, seed=seed)),
        ("LogisticRegression", "C", 10.0, lambda seed: LogisticRegressionBaseline(C=10.0, max_iter=1000, seed=seed)),
        ("RandomForest", "min_samples_leaf", 1, lambda seed: RawFeatureRandomForest(trees=300, seed=seed)),
        ("RandomForest", "min_samples_leaf", 2, lambda seed: RawFeatureRandomForest(trees=300, seed=seed)),
        ("RandomForest", "min_samples_leaf", 5, lambda seed: RawFeatureRandomForest(trees=300, seed=seed)),
        ("HistGradientBoosting", "leaf_l2", "15_0.0", lambda seed: HistGradientBoostingBaseline(max_leaf_nodes=15, l2_regularization=0.0, learning_rate=0.05, max_iter=200, seed=seed)),
        ("HistGradientBoosting", "leaf_l2", "15_1.0", lambda seed: HistGradientBoostingBaseline(max_leaf_nodes=15, l2_regularization=1.0, learning_rate=0.05, max_iter=200, seed=seed)),
        ("HistGradientBoosting", "leaf_l2", "15_10.0", lambda seed: HistGradientBoostingBaseline(max_leaf_nodes=15, l2_regularization=10.0, learning_rate=0.05, max_iter=200, seed=seed)),
        ("HistGradientBoosting", "leaf_l2", "31_0.0", lambda seed: HistGradientBoostingBaseline(max_leaf_nodes=31, l2_regularization=0.0, learning_rate=0.05, max_iter=200, seed=seed)),
        ("HistGradientBoosting", "leaf_l2", "31_1.0", lambda seed: HistGradientBoostingBaseline(max_leaf_nodes=31, l2_regularization=1.0, learning_rate=0.05, max_iter=200, seed=seed)),
        ("HistGradientBoosting", "leaf_l2", "31_10.0", lambda seed: HistGradientBoostingBaseline(max_leaf_nodes=31, l2_regularization=10.0, learning_rate=0.05, max_iter=200, seed=seed)),
        ("MLP", "alpha", 1e-4, lambda seed: MLPBaseline(hidden_layer_sizes=(128, 64), alpha=1e-4, max_iter=150, seed=seed)),
        ("MLP", "alpha", 1e-3, lambda seed: MLPBaseline(hidden_layer_sizes=(128, 64), alpha=1e-3, max_iter=150, seed=seed)),
        ("MLP", "alpha", 1e-2, lambda seed: MLPBaseline(hidden_layer_sizes=(128, 64), alpha=1e-2, max_iter=150, seed=seed)),
    ]

    rows = []
    oof_store: dict[tuple[str, str], tuple[list[np.ndarray], list[np.ndarray]]] = {}

    for model_name, param_name, param_val, builder in grid_specs:
        oof_probs, oof_y = [], []
        for fold_idx, (tr_b, val_b, cutoff) in enumerate(fold_batches):
            model = builder(7)
            if model_name == "RandomForest":
                model.model.set_params(min_samples_leaf=int(param_val))
            model.fit(tr_b, cutoff)
            probs = model.predict_proba(val_b)
            m = binary_risk_metrics(val_b.labels, probs, threshold=0.5, capacities=CAPACITIES)
            rows.append({
                "feature_family": family,
                "model": model_name,
                "param_name": param_name,
                "param_value": str(param_val),
                "fold": fold_idx + 1,
                "train_end": ORIGINS[fold_idx][0],
                "val_start": ORIGINS[fold_idx][0] + 1,
                "val_end": ORIGINS[fold_idx][1],
                **m,
            })
            oof_probs.append(probs)
            oof_y.append(val_b.labels)
        oof_store[(model_name, str(param_val))] = (oof_probs, oof_y)

    rv_df = pd.DataFrame(rows)
    summary = rv_df.groupby(["model", "param_name", "param_value"], as_index=False).agg(
        ap_mean=("ap", "mean"),
        roc_auc_mean=("roc_auc", "mean"),
        brier_mean=("brier", "mean"),
        f1_mean=("f1", "mean"),
        recall_at_5pct_mean=("recall_at_5pct", "mean"),
    )

    fam_frozen: dict[str, dict] = {}
    for model_name in ("LogisticRegression", "RandomForest", "HistGradientBoosting", "MLP"):
        sub = summary[summary["model"] == model_name].sort_values("ap_mean", ascending=False)
        best = sub.iloc[0]
        p_val_str = str(best["param_value"])
        p_name = str(best["param_name"])
        oof_p = np.concatenate(oof_store[(model_name, p_val_str)][0])
        oof_y = np.concatenate(oof_store[(model_name, p_val_str)][1])

        best_thr, best_f1 = 0.5, -1.0
        for thr in np.linspace(0.10, 0.90, 81):
            f1_val = binary_risk_metrics(oof_y, oof_p, threshold=float(thr), capacities=CAPACITIES)["f1"]
            if f1_val > best_f1:
                best_f1 = f1_val
                best_thr = float(round(thr, 2))

        platt_a, platt_b = _fit_platt(oof_p, oof_y)
        cal_p = _apply_platt(oof_p, platt_a, platt_b)
        raw_m = binary_risk_metrics(oof_y, oof_p, threshold=0.5, capacities=CAPACITIES)
        cal_m = binary_risk_metrics(oof_y, cal_p, threshold=0.5, capacities=CAPACITIES)
        oof_err = float(np.mean((oof_p >= 0.5).astype(int) != oof_y))

        parsed_param: object
        if model_name == "RandomForest":
            parsed_param = int(p_val_str)
        elif model_name == "HistGradientBoosting":
            leaf_s, l2_s = p_val_str.split("_")
            parsed_param = {"max_leaf_nodes": int(leaf_s), "l2_regularization": float(l2_s)}
        else:
            parsed_param = float(p_val_str)

        fam_frozen[model_name] = {
            "param_name": p_name,
            "param_value": parsed_param,
            "rolling_ap_mean": round(float(best["ap_mean"]), 6),
            "rolling_brier_mean": round(float(best["brier_mean"]), 6),
            "rolling_f1_at_0p5": round(float(best["f1_mean"]), 6),
            "oof_error_rate_at_0p5": round(oof_err, 6),
            "oof_n": int(len(oof_y)),
            "oof_best_threshold": best_thr,
            "oof_best_f1": round(float(best_f1), 6),
            "platt_coef": round(platt_a, 6),
            "platt_intercept": round(platt_b, 6),
            "oof_brier_raw": round(float(raw_m["brier"]), 6),
            "oof_brier_platt": round(float(cal_m["brier"]), 6),
            "oof_ece_raw": round(float(raw_m["ece"]), 6),
            "oof_ece_platt": round(float(cal_m["ece"]), 6),
        }

    print(f"[RollVal] family={family:5s} complete in {time.perf_counter()-t0:.1f}s", flush=True)
    return family, rows, fam_frozen


def _eval_graphsage_fold4(spec: dict) -> dict:
    t0 = time.perf_counter()
    fold4 = _W_FOLDS[-1]  # train t=1..30 -> val t=31..34
    fam = spec["family"]
    regime = spec["regime"]

    def _apply_reg(snaps):
        if regime == "none":
            return snaps
        return tuple(
            GraphSnapshot(s.timestamp, apply_ablation(s.graph, regime, 7 + int(s.timestamp)), s.label)
            for s in snaps
        )

    tr_snaps = _apply_reg(fold4.train)
    va_snaps = _apply_reg(fold4.test)
    tr_b, tr_lkp = _make_batch(_W_DATA, tr_snaps, fam)
    va_b, va_lkp = _make_batch(_W_DATA, va_snaps, fam)

    model = GraphSAGEBinaryStrict(
        seed=7,
        epochs=int(spec["epochs"]),
        hidden_channels=int(spec["hidden"]),
        num_layers=int(spec["num_layers"]),
        direction=str(spec["direction"]),
        scaler_scope=str(spec["scaler_scope"]),
    )
    model.fit(tr_b, 30, all_node_raw_lookup=tr_lkp)
    probs = model.predict_proba(va_b, all_node_raw_lookup=va_lkp)
    met = binary_risk_metrics(va_b.labels, probs, threshold=0.5, capacities=CAPACITIES)

    # Measure maximum absolute standardized feature magnitude across all Fold-4 val nodes
    va_all_arr = np.vstack(list(va_lkp.values()))
    max_z = float(np.max(np.abs(model.scaler.transform(va_all_arr))))

    out = {
        **spec,
        "n_params": model.count_parameters(),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "val_max_abs_scaled_z": round(max_z, 2),
        "val_ap": round(float(met["ap"]), 4),
        "val_roc_auc": round(float(met["roc_auc"]), 4),
        "val_brier": round(float(met["brier"]), 4),
        "val_ece": round(float(met["ece"]), 4),
        "val_f1": round(float(met["f1"]), 4),
        "val_pred_pos_rate": round(float(met["pred_pos_rate"]), 4),
        "val_recall_at_5pct": round(float(met["recall_at_5pct"]), 4),
    }
    print(
        f"[Fold4-GS] {spec['label']:34s} | params={out['n_params']:6d} | "
        f"maxZ={out['val_max_abs_scaled_z']:8.1f} | AP={out['val_ap']:.4f} | "
        f"F1={out['val_f1']:.4f} | ppr={out['val_pred_pos_rate']:.3f} ({out['elapsed_sec']}s)",
        flush=True,
    )
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Part 1: Tabular rolling validation across all 3 feature families in parallel
    all_rows = []
    by_family: dict[str, dict] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=3, initializer=_init_worker) as pool:
        for fam, rows, fam_frozen in pool.map(_eval_tabular_family, ["local", "agg", "full"]):
            all_rows.extend(rows)
            by_family[fam] = fam_frozen

    pd.DataFrame(all_rows).to_csv(OUTPUT_DIR / "rolling_validation_v2.csv", index=False)

    # Part 2: GraphSAGE pre-cutoff Fold-4 validation (scaler, epochs, depth, direction)
    gs_specs = [
        {"label": "3L_bidir_full_labeled_scaler_e120", "family": "full", "regime": "none", "hidden": 128, "epochs": 120, "num_layers": 3, "direction": "bidirectional", "scaler_scope": "labeled_only"},
        {"label": "3L_bidir_full_allnodes_scaler_e120", "family": "full", "regime": "none", "hidden": 128, "epochs": 120, "num_layers": 3, "direction": "bidirectional", "scaler_scope": "all_train_nodes"},
        {"label": "3L_bidir_full_allnodes_scaler_e200", "family": "full", "regime": "none", "hidden": 128, "epochs": 200, "num_layers": 3, "direction": "bidirectional", "scaler_scope": "all_train_nodes"},
        {"label": "3L_bidir_local_labeled_scaler_e120", "family": "local", "regime": "none", "hidden": 128, "epochs": 120, "num_layers": 3, "direction": "bidirectional", "scaler_scope": "labeled_only"},
        {"label": "3L_bidir_local_allnodes_scaler_e120", "family": "local", "regime": "none", "hidden": 128, "epochs": 120, "num_layers": 3, "direction": "bidirectional", "scaler_scope": "all_train_nodes"},
        {"label": "1L_bidir_local_none", "family": "local", "regime": "none", "hidden": 128, "epochs": 120, "num_layers": 1, "direction": "bidirectional", "scaler_scope": "all_train_nodes"},
        {"label": "1L_bidir_local_edge_removed", "family": "local", "regime": "edge_removed", "hidden": 128, "epochs": 120, "num_layers": 1, "direction": "bidirectional", "scaler_scope": "all_train_nodes"},
        {"label": "2L_bidir_local_none", "family": "local", "regime": "none", "hidden": 128, "epochs": 120, "num_layers": 2, "direction": "bidirectional", "scaler_scope": "all_train_nodes"},
        {"label": "2L_bidir_local_edge_removed", "family": "local", "regime": "edge_removed", "hidden": 128, "epochs": 120, "num_layers": 2, "direction": "bidirectional", "scaler_scope": "all_train_nodes"},
        {"label": "2L_backward_local_none", "family": "local", "regime": "none", "hidden": 128, "epochs": 120, "num_layers": 2, "direction": "backward", "scaler_scope": "all_train_nodes"},
        {"label": "2L_forward_local_none", "family": "local", "regime": "none", "hidden": 128, "epochs": 120, "num_layers": 2, "direction": "forward", "scaler_scope": "all_train_nodes"},
        {"label": "2L_directed_dual_local_none", "family": "local", "regime": "none", "hidden": 128, "epochs": 120, "num_layers": 2, "direction": "directed_dual", "scaler_scope": "all_train_nodes"},
    ]
    with concurrent.futures.ProcessPoolExecutor(max_workers=4, initializer=_init_worker) as pool:
        gs_fold4 = list(pool.map(_eval_graphsage_fold4, gs_specs))

    (OUTPUT_DIR / "graphsage_fold4_validation.json").write_text(json.dumps(gs_fold4, indent=2) + "\n")

    frozen = {
        "protocol_version": "2.0-remediated",
        "selection_criterion": "mean_rolling_validation_ap_t1_to_34_per_model_and_feature_family",
        "origins": [list(o) for o in ORIGINS],
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "by_feature_family": by_family,
        "models": by_family["full"],  # convenience alias for full-feature defaults
    }
    (OUTPUT_DIR / "frozen_hyperparams_v2.json").write_text(json.dumps(frozen, indent=2) + "\n")
    print(f"\nStage 2 v2 finished in {(time.perf_counter()-t0)/60.0:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
