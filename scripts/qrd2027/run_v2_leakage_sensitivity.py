"""Focused Leakage-Restricted Feature Sensitivity Analysis (Safar et al., 2026 Audit).

Partition of Elliptic's 165 raw features (raw_k = Elliptic Feature k+2, verified against
Safar et al., 2026 / nesfit/DeanonymizedEllipticBitcoinDataset and empirical CSV statistics):
  - tx_only_18:          18 historically available transaction-scoped features (F2, F3, F5-F7, F9-F15, F17-F22)
  - in_tx_30:            30 historically available input-tx features (F95-F112, F119-F130)
  - causal_42_no_height: 42 historically available features excluding input-tx block height (code key preserved for artifact parity)
  - causal_48:           48 historically available / temporally admissible features (tx_only_18 + in_tx_30; code key preserved)
  - addr_leaked_72:      72 fixed-cutoff (block 575,059) address-derived features (F23-F94)
  - fwd_leaked_30:       30 future output-tx features (F131-F148, F155-F166)
  - unidentified_15:     15 unidentified / unverifiable features in Safar et al. (2026) (F4, F8, F16, F113-F118, F149-F154)
Partition identity: 18 + 72 + 30 + 30 + 15 = 165 (exact disjoint cover).

Important scientific caveats:
  - Temporal admissibility by recovered semantics does NOT establish entity- or address-independent
    generalization (shared Bitcoin addresses and address-derived labels span splits; Safar et al., Sec. 4.3).
  - Subset restriction simultaneously reduces dimensionality and removes dynamic point-in-time address
    history; AP drops cannot be attributed solely to leakage removal.
  - RF Gini importance is reported strictly as descriptive, model-dependent split-impurity evidence.

All hyperparameters, OOF decision thresholds, and Platt calibration parameters are tuned
strictly inside t<=34 via 4-fold expanding rolling-origin validation, matching Protocol v2.0.
Outputs are written strictly to results/qrd2027_v2_leakage_sensitivity/ without touching
results/qrd2027_v2/ or results/qrd2027/.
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
    HistGradientBoostingBaseline,
    LogisticRegressionBaseline,
    NodeBatch,
    RawFeatureRandomForest,
)
from atct.metrics import (
    binary_risk_metrics,
    bootstrap_mean_ci,
    full_stream_queue_metrics,
    per_timestep_risk_metrics,
)
from atct.protocol import rolling_origin_splits

OUTPUT_DIR = Path("results/qrd2027_v2_leakage_sensitivity")
ORIGINS = ((18, 22), (22, 26), (26, 30), (30, 34))
SEEDS = (7, 19, 31, 43, 59, 71, 83, 97, 109, 127)
CAPACITIES = (0.01, 0.02, 0.05, 0.10)

# Elliptic Feature f (1-indexed, f in 2..166) -> 0-based index (f - 2) in raw_000..raw_164
TX_ONLY_18_FEATS = [2, 3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20, 21, 22]
ADDR_LEAKED_72_FEATS = list(range(23, 95))
IN_TX_30_FEATS = list(range(95, 113)) + list(range(119, 131))
IN_TX_NO_HEIGHT_24_FEATS = list(range(95, 101)) + list(range(107, 113)) + list(range(119, 131))
FWD_LEAKED_30_FEATS = list(range(131, 149)) + list(range(155, 167))
UNIDENTIFIED_15_FEATS = [4, 8, 16] + list(range(113, 119)) + list(range(149, 155))

# Exact disjoint partition assertion across all 165 features (F2..F166)
_ALL_PART = TX_ONLY_18_FEATS + ADDR_LEAKED_72_FEATS + IN_TX_30_FEATS + FWD_LEAKED_30_FEATS + UNIDENTIFIED_15_FEATS
assert len(_ALL_PART) == 165 and sorted(_ALL_PART) == list(range(2, 167)), "Feature partition mismatch!"

SUBSETS: dict[str, list[int]] = {
    "tx_only_18": [f - 2 for f in TX_ONLY_18_FEATS],
    "causal_42_no_height": [f - 2 for f in TX_ONLY_18_FEATS + IN_TX_NO_HEIGHT_24_FEATS],
    "causal_48": [f - 2 for f in TX_ONLY_18_FEATS + IN_TX_30_FEATS],
    "addr_leaked_72": [f - 2 for f in ADDR_LEAKED_72_FEATS],
    "fwd_leaked_30": [f - 2 for f in FWD_LEAKED_30_FEATS],
    "unidentified_15": [f - 2 for f in UNIDENTIFIED_15_FEATS],
}

_W_DATA = None
_W_FOLDS = None


def _init_worker() -> None:
    global _W_DATA, _W_FOLDS
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    _W_DATA = EllipticAdapter("data/raw/elliptic", cutoff=34, verify_canonical_counts=True).load()
    _W_FOLDS = rolling_origin_splits(_W_DATA.snapshots, origins=ORIGINS)


def _make_batch(data, snapshots, col_idx: list[int], include_unknown: bool = False) -> NodeBatch:
    rows = []
    for snap in snapshots:
        for node in sorted(snap.graph.nodes(), key=str):
            attrs = snap.graph.nodes[node]
            if int(attrs.get("timestep", snap.timestamp)) != snap.timestamp:
                continue
            lbl = data.labels.get(str(node), np.nan)
            if include_unknown:
                rows.append((str(node), int(snap.timestamp), -1 if np.isnan(lbl) else int(lbl)))
            elif not np.isnan(lbl):
                rows.append((str(node), int(snap.timestamp), int(lbl)))
    node_ids = np.asarray([r[0] for r in rows])
    timestamps = np.asarray([r[1] for r in rows], dtype=int)
    labels = np.asarray([r[2] for r in rows], dtype=int)
    raw = data.raw_features.loc[node_ids].to_numpy(dtype=float)[:, col_idx]
    topo = np.zeros((len(rows), 0), dtype=float)
    graphs = {int(s.timestamp): s.graph for s in snapshots}
    return NodeBatch(node_ids, timestamps, raw, topo, labels, graphs)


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


def _best_oof_threshold(probs: np.ndarray, y: np.ndarray) -> float:
    from sklearn.metrics import f1_score

    best_thr, best_f1 = 0.5, -1.0
    for thr in np.linspace(0.05, 0.95, 91):
        val = float(f1_score(y, (probs >= thr).astype(int), zero_division=0))
        if val > best_f1:
            best_f1 = val
            best_thr = float(thr)
    return best_thr


def _run_subset(subset_name: str) -> dict:
    t0 = time.perf_counter()
    col_idx = SUBSETS[subset_name]
    fold_batches = [
        (_make_batch(_W_DATA, f.train, col_idx, False), _make_batch(_W_DATA, f.test, col_idx, False), f.cutoff)
        for f in _W_FOLDS
    ]

    grid_specs = [
        ("LogisticRegression", "C", "0.1", lambda seed: LogisticRegressionBaseline(C=0.1, max_iter=1000, seed=seed)),
        ("LogisticRegression", "C", "1.0", lambda seed: LogisticRegressionBaseline(C=1.0, max_iter=1000, seed=seed)),
        ("LogisticRegression", "C", "10.0", lambda seed: LogisticRegressionBaseline(C=10.0, max_iter=1000, seed=seed)),
        ("RandomForest", "min_samples_leaf", "1", lambda seed: RawFeatureRandomForest(trees=300, seed=seed)),
        ("RandomForest", "min_samples_leaf", "2", lambda seed: RawFeatureRandomForest(trees=300, seed=seed)),
        ("RandomForest", "min_samples_leaf", "5", lambda seed: RawFeatureRandomForest(trees=300, seed=seed)),
        ("HistGradientBoosting", "leaf_l2", "15_0.0", lambda seed: HistGradientBoostingBaseline(max_leaf_nodes=15, l2_regularization=0.0, learning_rate=0.05, max_iter=200, seed=seed)),
        ("HistGradientBoosting", "leaf_l2", "15_1.0", lambda seed: HistGradientBoostingBaseline(max_leaf_nodes=15, l2_regularization=1.0, learning_rate=0.05, max_iter=200, seed=seed)),
        ("HistGradientBoosting", "leaf_l2", "15_10.0", lambda seed: HistGradientBoostingBaseline(max_leaf_nodes=15, l2_regularization=10.0, learning_rate=0.05, max_iter=200, seed=seed)),
        ("HistGradientBoosting", "leaf_l2", "31_0.0", lambda seed: HistGradientBoostingBaseline(max_leaf_nodes=31, l2_regularization=0.0, learning_rate=0.05, max_iter=200, seed=seed)),
        ("HistGradientBoosting", "leaf_l2", "31_1.0", lambda seed: HistGradientBoostingBaseline(max_leaf_nodes=31, l2_regularization=1.0, learning_rate=0.05, max_iter=200, seed=seed)),
        ("HistGradientBoosting", "leaf_l2", "31_10.0", lambda seed: HistGradientBoostingBaseline(max_leaf_nodes=31, l2_regularization=10.0, learning_rate=0.05, max_iter=200, seed=seed)),
    ]

    cv_scores: dict[tuple[str, str], list[float]] = {}
    oof_store: dict[tuple[str, str], tuple[list[np.ndarray], list[np.ndarray]]] = {}
    builders: dict[tuple[str, str], object] = {}

    for model_name, _, param_val, builder in grid_specs:
        builders[(model_name, param_val)] = builder
        oof_p, oof_y, fold_aps = [], [], []
        for tr_b, val_b, cutoff in fold_batches:
            m = builder(7)
            if model_name == "RandomForest":
                m.model.set_params(min_samples_leaf=int(param_val))
            m.fit(tr_b, cutoff)
            p = m.predict_proba(val_b)
            met = binary_risk_metrics(val_b.labels, p, threshold=0.5, capacities=CAPACITIES)
            fold_aps.append(met["ap"])
            oof_p.append(p)
            oof_y.append(val_b.labels)
        cv_scores[(model_name, param_val)] = fold_aps
        oof_store[(model_name, param_val)] = (oof_p, oof_y)

    # Full training (t<=34) and test (t=35..49) batches
    train_snaps = [s for s in _W_DATA.snapshots if s.timestamp <= 34]
    test_snaps = [s for s in _W_DATA.snapshots if s.timestamp >= 35]
    tr_full = _make_batch(_W_DATA, train_snaps, col_idx, False)
    te_lab = _make_batch(_W_DATA, test_snaps, col_idx, False)
    te_all = _make_batch(_W_DATA, test_snaps, col_idx, True)

    seed_rows = []
    fs_rows = []
    frozen_info = {}

    for model_name in ("LogisticRegression", "RandomForest", "HistGradientBoosting"):
        candidates = [(pv, float(np.mean(aps))) for (mn, pv), aps in cv_scores.items() if mn == model_name]
        best_pv, best_cv_ap = sorted(candidates, key=lambda x: x[1], reverse=True)[0]
        oof_p = np.concatenate(oof_store[(model_name, best_pv)][0])
        oof_y = np.concatenate(oof_store[(model_name, best_pv)][1])
        oof_thr = _best_oof_threshold(oof_p, oof_y)
        platt_a, platt_b = _fit_platt(oof_p, oof_y)
        frozen_info[model_name] = {
            "best_param": best_pv,
            "cv_ap_mean": best_cv_ap,
            "oof_threshold": oof_thr,
            "platt_coef": platt_a,
            "platt_intercept": platt_b,
        }

        # Deterministic models (LR, HistGBDT) only need 1 run (replicated? No: record n_eff=1 cleanly,
        # evaluate once on seed=7 to avoid pseudo-replication while keeping RF on all 10 seeds).
        run_seeds = SEEDS if model_name == "RandomForest" else (7,)
        builder = builders[(model_name, best_pv)]
        for seed in run_seeds:
            m = builder(seed)
            if model_name == "RandomForest":
                m.model.set_params(min_samples_leaf=int(best_pv))
            m.fit(tr_full, 34)
            p_lab = m.predict_proba(te_lab)
            p_lab_platt = _apply_platt(p_lab, platt_a, platt_b)
            met = binary_risk_metrics(te_lab.labels, p_lab, threshold=0.5, capacities=CAPACITIES)
            met_thr = binary_risk_metrics(te_lab.labels, p_lab, threshold=oof_thr, capacities=CAPACITIES)
            met_platt = binary_risk_metrics(te_lab.labels, p_lab_platt, threshold=0.5, capacities=CAPACITIES)
            ts_rows = per_timestep_risk_metrics(te_lab.timestamps, te_lab.labels, p_lab, threshold=0.5, capacities=CAPACITIES)
            pre_ap = float(np.mean([r["ap"] for r in ts_rows if r["timestep"] <= 42]))
            post_ap = float(np.mean([r["ap"] for r in ts_rows if r["timestep"] >= 43]))
            seed_rows.append({
                "subset": subset_name,
                "n_features": len(col_idx),
                "model": model_name,
                "seed": seed,
                "best_param": best_pv,
                "cv_ap_mean": best_cv_ap,
                **met,
                "f1_oof_thr": met_thr["f1"],
                "brier_platt": met_platt["brier"],
                "ece_platt": met_platt["ece"],
                "pre35_42_ap_mean": pre_ap,
                "post43_49_ap_mean": post_ap,
            })
            p_all = m.predict_proba(te_all)
            fs_met = full_stream_queue_metrics(te_all.labels, p_all, capacities=CAPACITIES, threshold=0.5)
            fs_rows.append({
                "subset": subset_name,
                "n_features": len(col_idx),
                "model": model_name,
                "seed": seed,
                **fs_met,
            })

    elapsed = time.perf_counter() - t0
    return {
        "subset": subset_name,
        "elapsed_sec": elapsed,
        "frozen": frozen_info,
        "seed_rows": seed_rows,
        "fs_rows": fs_rows,
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    # 1. Also compute training-period (t<=34) RF Gini feature-family importance share across all 165 cols
    data = EllipticAdapter("data/raw/elliptic", cutoff=34, verify_canonical_counts=True).load()
    train_snaps = [s for s in data.snapshots if s.timestamp <= 34]
    tr_165 = _make_batch(data, train_snaps, list(range(165)), False)
    rf_imp = RawFeatureRandomForest(trees=300, seed=7)
    rf_imp.model.set_params(min_samples_leaf=2)
    rf_imp.fit(tr_165, 34)
    imp = rf_imp.model.feature_importances_
    family_importance = {
        "tx_only_18": float(imp[[f - 2 for f in TX_ONLY_18_FEATS]].sum()),
        "addr_leaked_72": float(imp[[f - 2 for f in ADDR_LEAKED_72_FEATS]].sum()),
        "in_tx_30": float(imp[[f - 2 for f in IN_TX_30_FEATS]].sum()),
        "fwd_leaked_30": float(imp[[f - 2 for f in FWD_LEAKED_30_FEATS]].sum()),
        "unidentified_15": float(imp[[f - 2 for f in UNIDENTIFIED_15_FEATS]].sum()),
    }
    top15_idx = np.argsort(imp)[::-1][:15]
    top15_feats = [
        {"raw_col": f"raw_{int(i):03d}", "elliptic_feature": int(i + 2), "gini_importance": float(imp[i])}
        for i in top15_idx
    ]

    # 2. Run all 6 subsets in parallel (single-threaded workers)
    all_seed_rows = []
    all_fs_rows = []
    all_frozen = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=4, initializer=_init_worker) as pool:
        for res in pool.map(_run_subset, list(SUBSETS.keys())):
            print(f"[done] {res['subset']} in {res['elapsed_sec']:.1f}s")
            all_frozen[res["subset"]] = res["frozen"]
            all_seed_rows.extend(res["seed_rows"])
            all_fs_rows.extend(res["fs_rows"])

    seed_df = pd.DataFrame(all_seed_rows)
    fs_df = pd.DataFrame(all_fs_rows)
    seed_df.to_csv(OUTPUT_DIR / "leakage_sensitivity_per_seed.csv", index=False)
    fs_df.to_csv(OUTPUT_DIR / "leakage_sensitivity_full_stream_per_seed.csv", index=False)

    # Summarize cleanly
    summary_rows = []
    for (subset, n_feat, model), grp in seed_df.groupby(["subset", "n_features", "model"], sort=False):
        ap_mean, ap_lo, ap_hi = bootstrap_mean_ci(grp["ap"].to_numpy(), seed=0, draws=2000) if len(grp) > 1 else (float(grp["ap"].iloc[0]), float(grp["ap"].iloc[0]), float(grp["ap"].iloc[0]))
        fs_grp = fs_df[(fs_df["subset"] == subset) & (fs_df["model"] == model)]
        summary_rows.append({
            "subset": subset,
            "n_features": int(n_feat),
            "model": model,
            "n_runs": int(len(grp)),
            "best_param": str(grp["best_param"].iloc[0]),
            "cv_ap_mean": float(grp["cv_ap_mean"].mean()),
            "ap_mean": ap_mean,
            "ap_ci_lo": ap_lo,
            "ap_ci_hi": ap_hi,
            "roc_auc_mean": float(grp["roc_auc"].mean()),
            "f1_mean": float(grp["f1"].mean()),
            "f1_oof_thr_mean": float(grp["f1_oof_thr"].mean()),
            "brier_mean": float(grp["brier"].mean()),
            "brier_platt_mean": float(grp["brier_platt"].mean()),
            "recall_at_5pct_lab": float(grp["recall_at_5pct"].mean()),
            "prec_at_5pct_lab": float(grp["precision_at_5pct"].mean()),
            "pre35_42_ap_mean": float(grp["pre35_42_ap_mean"].mean()),
            "post43_49_ap_mean": float(grp["post43_49_ap_mean"].mean()),
            "fs_unk_share_5pct": float(fs_grp["unknown_share_5pct"].mean()),
            "fs_prec_lb_5pct": float(fs_grp["prec_lb_5pct"].mean()),
            "fs_prec_ub_5pct": float(fs_grp["prec_ub_5pct"].mean()),
            "fs_licit_share_5pct": float(fs_grp["licit_fp_rate_5pct"].mean()),
            "fs_known_recall_5pct": float(fs_grp["known_recall_5pct"].mean()),
        })

    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(OUTPUT_DIR / "leakage_sensitivity_summary.csv", index=False)

    meta = {
        "total_elapsed_sec": float(time.perf_counter() - t_start),
        "partition_counts": {
            "tx_only_18": len(TX_ONLY_18_FEATS),
            "addr_leaked_72": len(ADDR_LEAKED_72_FEATS),
            "in_tx_30": len(IN_TX_30_FEATS),
            "fwd_leaked_30": len(FWD_LEAKED_30_FEATS),
            "unidentified_15": len(UNIDENTIFIED_15_FEATS),
            "total": 165,
        },
        "train_rf_full_gini_importance_by_family": family_importance,
        "train_rf_full_top15_features": top15_feats,
        "frozen_hyperparams": all_frozen,
    }
    (OUTPUT_DIR / "leakage_sensitivity_meta.json").write_text(json.dumps(meta, indent=2))
    print("\n=== RF (t<=34, full 165) Gini Importance Share by Feature Family ===")
    for k, v in family_importance.items():
        print(f"  {k:20s}: {v*100:5.2f}%")
    print("\n=== Summary Table ===")
    print(sum_df[["subset", "n_features", "model", "cv_ap_mean", "ap_mean", "roc_auc_mean", "f1_mean", "brier_mean", "pre35_42_ap_mean", "post43_49_ap_mean", "fs_prec_lb_5pct", "fs_prec_ub_5pct", "fs_known_recall_5pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
