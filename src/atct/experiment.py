"""Chronological baseline/adaptation experiment with auditable output."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

from .ablation import degree_preserving_rewire
from .drift import DriftMonitor
from .metrics import paired_bootstrap_delta
from .synthetic import make_stream
from .topology import FEATURE_NAMES, global_features


@dataclass(frozen=True)
class RunResult:
    seed: int
    static_f1: float
    adaptive_f1: float
    static_precision: float
    adaptive_precision: float
    static_recall: float
    adaptive_recall: float
    alarms: int
    mean_descriptor_shift: float


def _predict_score(model: RandomForestClassifier, scaler: StandardScaler, x: np.ndarray) -> int:
    return int(model.predict(scaler.transform(x[None, :]))[0])


def run_seed(config: dict, seed: int) -> RunResult:
    stream_cfg, model_cfg, drift_cfg, ablation_cfg = (config[k] for k in ("stream", "model", "drift", "ablation"))
    snapshots = make_stream(seed=seed, **{k: stream_cfg[k] for k in ("snapshots", "nodes", "drift_at")})
    x = np.vstack([global_features(s.graph) for s in snapshots])
    y = np.asarray([s.label for s in snapshots], dtype=int)
    train_end = stream_cfg["train_end"]
    if train_end >= len(snapshots) - 2:
        raise ValueError("train_end must leave a test suffix")
    scaler = StandardScaler().fit(x[: train_end + 1])
    static = RandomForestClassifier(n_estimators=model_cfg["trees"], random_state=seed, class_weight="balanced", n_jobs=-1)
    adaptive = RandomForestClassifier(n_estimators=model_cfg["trees"], random_state=seed + 1, class_weight="balanced", n_jobs=-1)
    static.fit(scaler.transform(x[: train_end + 1]), y[: train_end + 1])
    adaptive.fit(scaler.transform(x[: train_end + 1]), y[: train_end + 1])
    monitor = DriftMonitor(**drift_cfg)
    for row in x[: train_end + 1]:
        monitor.update(row)
    static_pred, adaptive_pred, truth = [], [], []
    alarms = 0
    for t in range(train_end + 1, len(snapshots)):
        static_pred.append(_predict_score(static, scaler, x[t]))
        adaptive_pred.append(_predict_score(adaptive, scaler, x[t]))
        truth.append(y[t])
        alarm, _ = monitor.update(x[t])
        if alarm:
            alarms += 1
            start = max(0, t - model_cfg["retrain_window"] + 1)
            # Train only on labels that are available by the end of t.
            adaptive.fit(scaler.transform(x[start : t + 1]), y[start : t + 1])
    truth_arr = np.asarray(truth)
    rewired = [degree_preserving_rewire(s.graph, ablation_cfg["rewiring_fraction"], seed + s.timestamp) for s in snapshots]
    original = np.vstack([global_features(s.graph) for s in snapshots])
    perturbed = np.vstack([global_features(g) for g in rewired])
    denom = np.maximum(np.abs(original).mean(axis=0), 1e-8)
    descriptor_shift = float(np.mean(np.abs(original - perturbed) / denom))
    return RunResult(
        seed=seed,
        static_f1=f1_score(truth_arr, static_pred, zero_division=0), adaptive_f1=f1_score(truth_arr, adaptive_pred, zero_division=0),
        static_precision=precision_score(truth_arr, static_pred, zero_division=0), adaptive_precision=precision_score(truth_arr, adaptive_pred, zero_division=0),
        static_recall=recall_score(truth_arr, static_pred, zero_division=0), adaptive_recall=recall_score(truth_arr, adaptive_pred, zero_division=0),
        alarms=alarms, mean_descriptor_shift=descriptor_shift,
    )


def run_experiment(config: dict) -> tuple[pd.DataFrame, dict]:
    rows = [asdict(run_seed(config, int(seed))) for seed in config["experiment"]["seeds"]]
    frame = pd.DataFrame(rows)
    mean, low, high = paired_bootstrap_delta(frame.adaptive_f1.to_numpy(), frame.static_f1.to_numpy(), seed=0)
    summary = {
        "experiment": config["experiment"]["name"],
        "seeds": frame.seed.tolist(),
        "metrics": {key: float(frame[key].mean()) for key in frame.columns if key != "seed"},
        "adaptive_minus_static_f1": {"mean": mean, "bootstrap_95_ci": [low, high]},
        "feature_names": list(FEATURE_NAMES),
        "interpretation": "Synthetic smoke-test only; not evidence for blockchain performance or causality.",
    }
    return frame, summary


def save_experiment(config: dict) -> dict:
    output = Path(config["experiment"]["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    frame, summary = run_experiment(config)
    frame.to_csv(output / "per_seed.csv", index=False)
    frame.describe().T.to_csv(output / "metrics.csv")
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
