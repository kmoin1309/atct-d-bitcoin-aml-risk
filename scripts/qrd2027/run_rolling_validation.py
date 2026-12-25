"""QRD 2027 Stage 2: Rolling-origin temporal validation strictly inside t=1..34.

Selects frozen hyperparameters, threshold check, and Platt calibration parameters strictly
within the historical training prefix before touching the held-out test suffix (t=35..49).

Outputs under results/qrd2027/:
  - rolling_validation.csv
  - frozen_hyperparams.json
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from atct.adapters.elliptic import EllipticAdapter
from atct.baselines import (
    LogisticRegressionBaseline,
    MLPBaseline,
    NodeBatch,
    RawFeatureRandomForest,
    select_feature_family,
)
from atct.metrics import binary_risk_metrics
from atct.protocol import rolling_origin_splits

OUTPUT_DIR = Path("results/qrd2027")
ORIGINS = ((18, 22), (22, 26), (26, 30), (30, 34))
CAPACITIES = (0.01, 0.02, 0.05)


def _make_batch(data, snapshots, family: str = "full") -> NodeBatch:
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


def main() -> None:
    t0 = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = EllipticAdapter("data/raw/elliptic", cutoff=34, verify_canonical_counts=True).load()
    folds = rolling_origin_splits(data.snapshots, origins=ORIGINS)
    fold_batches = [(_make_batch(data, f.train, "full"), _make_batch(data, f.test, "full"), f.cutoff) for f in folds]

    grid_specs = [
        ("LogisticRegression", "C", 0.1, lambda seed: LogisticRegressionBaseline(C=0.1, max_iter=1000, seed=seed)),
        ("LogisticRegression", "C", 1.0, lambda seed: LogisticRegressionBaseline(C=1.0, max_iter=1000, seed=seed)),
        ("LogisticRegression", "C", 10.0, lambda seed: LogisticRegressionBaseline(C=10.0, max_iter=1000, seed=seed)),
        ("RandomForest", "min_samples_leaf", 1, lambda seed: RawFeatureRandomForest(trees=300, seed=seed)),
        ("RandomForest", "min_samples_leaf", 2, lambda seed: RawFeatureRandomForest(trees=300, seed=seed)),
        ("RandomForest", "min_samples_leaf", 5, lambda seed: RawFeatureRandomForest(trees=300, seed=seed)),
        ("MLP", "alpha", 1e-4, lambda seed: MLPBaseline(hidden_layer_sizes=(128, 64), alpha=1e-4, max_iter=150, seed=seed)),
        ("MLP", "alpha", 1e-3, lambda seed: MLPBaseline(hidden_layer_sizes=(128, 64), alpha=1e-3, max_iter=150, seed=seed)),
        ("MLP", "alpha", 1e-2, lambda seed: MLPBaseline(hidden_layer_sizes=(128, 64), alpha=1e-2, max_iter=150, seed=seed)),
    ]

    rows = []
    oof_store: dict[tuple[str, float], tuple[list[np.ndarray], list[np.ndarray]]] = {}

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
                "model": model_name,
                "param_name": param_name,
                "param_value": param_val,
                "fold": fold_idx + 1,
                "train_end": ORIGINS[fold_idx][0],
                "val_start": ORIGINS[fold_idx][0] + 1,
                "val_end": ORIGINS[fold_idx][1],
                **m,
            })
            oof_probs.append(probs)
            oof_y.append(val_b.labels)
        oof_store[(model_name, param_val)] = (oof_probs, oof_y)
        mean_ap = float(np.mean([r["ap"] for r in rows if r["model"] == model_name and r["param_value"] == param_val]))
        mean_brier = float(np.mean([r["brier"] for r in rows if r["model"] == model_name and r["param_value"] == param_val]))
        print(f"[RollVal] {model_name:18s} {param_name}={param_val:<5} -> mean AP={mean_ap:.4f}  Brier={mean_brier:.4f}", flush=True)

    rv_df = pd.DataFrame(rows)
    rv_df.to_csv(OUTPUT_DIR / "rolling_validation.csv", index=False)

    # Select best hyperparameter per model by mean rolling-validation AP
    summary = rv_df.groupby(["model", "param_name", "param_value"], as_index=False).agg(
        ap_mean=("ap", "mean"),
        roc_auc_mean=("roc_auc", "mean"),
        brier_mean=("brier", "mean"),
        f1_mean=("f1", "mean"),
        recall_at_5pct_mean=("recall_at_5pct", "mean"),
    )

    frozen: dict[str, dict[str, object]] = {
        "selection_criterion": "mean_rolling_validation_ap_t1_to_34",
        "origins": [list(o) for o in ORIGINS],
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "models": {},
    }
    for model_name in ("LogisticRegression", "RandomForest", "MLP"):
        sub = summary[summary["model"] == model_name].sort_values("ap_mean", ascending=False)
        best = sub.iloc[0]
        p_val = best["param_value"]
        p_name = str(best["param_name"])
        oof_p = np.concatenate(oof_store[(model_name, p_val)][0])
        oof_y = np.concatenate(oof_store[(model_name, p_val)][1])

        # Threshold search on rolling OOF (strictly within t <= 34)
        best_thr, best_f1 = 0.5, -1.0
        for thr in np.linspace(0.10, 0.90, 81):
            f1_val = binary_risk_metrics(oof_y, oof_p, threshold=float(thr), capacities=CAPACITIES)["f1"]
            if f1_val > best_f1:
                best_f1 = f1_val
                best_thr = float(round(thr, 2))

        # Platt scaling fit strictly on rolling OOF (t <= 34)
        platt_a, platt_b = _fit_platt(oof_p, oof_y)
        cal_p = _apply_platt(oof_p, platt_a, platt_b)
        raw_brier = binary_risk_metrics(oof_y, oof_p, threshold=0.5, capacities=CAPACITIES)["brier"]
        cal_brier = binary_risk_metrics(oof_y, cal_p, threshold=0.5, capacities=CAPACITIES)["brier"]

        frozen["models"][model_name] = {
            "param_name": p_name,
            "param_value": int(p_val) if model_name == "RandomForest" else float(p_val),
            "rolling_ap_mean": float(best["ap_mean"]),
            "rolling_brier_mean": float(best["brier_mean"]),
            "rolling_f1_at_0p5": float(best["f1_mean"]),
            "oof_best_threshold": best_thr,
            "oof_best_f1": float(best_f1),
            "platt_coef": platt_a,
            "platt_intercept": platt_b,
            "oof_brier_raw": float(raw_brier),
            "oof_brier_platt": float(cal_brier),
        }

    (OUTPUT_DIR / "frozen_hyperparams.json").write_text(json.dumps(frozen, indent=2) + "\n")
    print("\nFrozen hyperparameters (strictly from t=1..34 rolling validation):")
    print(json.dumps(frozen, indent=2))


if __name__ == "__main__":
    main()
