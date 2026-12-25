"""Orchestration for the minimal, real-data ATCT-D Elliptic pilot."""

from __future__ import annotations

import json
import gc
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from .adapters.elliptic import EllipticAdapter, EllipticData
from .baselines import AdaptiveRFDrift, GraphSAGEStrict, NodeBatch, RawFeatureRandomForest, TopoAugmentedRF
from .causal import CausalScreenResult, granger_screen
from .metrics import bootstrap_mean_ci, paired_bootstrap_delta
from .protocol import assert_no_temporal_leakage, chronological_split, per_timestep_binary_metrics
from .rewiring import apply_ablation
from .topology import PILOT_TOPOLOGY_FEATURE_NAMES, pilot_topology_features
from .types import GraphSnapshot


REQUIRED_MODELS = ("RawFeatureRandomForest", "GraphSAGEStrict", "AdaptiveRFDrift", "TopoAugmentedRF")


def _node_batch(data: EllipticData, snapshots: tuple[GraphSnapshot, ...], topology_by_time: dict[int, np.ndarray]) -> NodeBatch:
    rows = []
    for snapshot in snapshots:
        for node in sorted(snapshot.graph.nodes()):
            attributes = snapshot.graph.nodes[node]
            if int(attributes.get("timestep", snapshot.timestamp)) != snapshot.timestamp:
                continue
            label = data.labels.get(str(node), np.nan)
            if pd.notna(label):
                rows.append((str(node), snapshot.timestamp, int(label)))
    if not rows:
        raise ValueError("split has no licit/illicit labels to train or score")
    node_ids = np.asarray([row[0] for row in rows])
    timestamps = np.asarray([row[1] for row in rows], dtype=int)
    labels = np.asarray([row[2] for row in rows], dtype=int)
    raw = data.raw_features.loc[node_ids].to_numpy(dtype=float)
    topo = np.vstack([topology_by_time[int(time)] for time in timestamps])
    return NodeBatch(node_ids, timestamps, raw, topo, labels, {snapshot.timestamp: snapshot.graph for snapshot in snapshots})


def _graph_variant(snapshots: tuple[GraphSnapshot, ...], condition: str, seed: int) -> tuple[GraphSnapshot, ...]:
    return tuple(GraphSnapshot(snapshot.timestamp, apply_ablation(snapshot.graph, condition, seed + snapshot.timestamp), snapshot.label) for snapshot in snapshots)


def _screen_topology(data: EllipticData, train: tuple[GraphSnapshot, ...], p_value: float, max_lag: int) -> tuple[dict[int, np.ndarray], CausalScreenResult]:
    topology = {snapshot.timestamp: pilot_topology_features(snapshot.graph) for snapshot in train}
    rate = []
    for snapshot in train:
        current_nodes = [str(node) for node, attributes in snapshot.graph.nodes(data=True) if int(attributes.get("timestep", snapshot.timestamp)) == snapshot.timestamp]
        labels = data.labels.reindex(current_nodes).dropna()
        rate.append(float(labels.mean()) if len(labels) else 0.0)
    result = granger_screen(np.vstack([topology[s.timestamp] for s in train]), np.asarray(rate), PILOT_TOPOLOGY_FEATURE_NAMES, p_value, max_lag)
    return topology, result


def _instantiate(name: str, config: dict, seed: int, screen: CausalScreenResult):
    trees = int(config["models_config"].get("trees", 300))
    if name == "RawFeatureRandomForest":
        return RawFeatureRandomForest(trees, seed)
    if name == "GraphSAGEStrict":
        return GraphSAGEStrict(seed, int(config["models_config"].get("graphsage_max_iter", 200)))
    if name == "AdaptiveRFDrift":
        return AdaptiveRFDrift(trees, seed, int(config["models_config"].get("retrain_window", 5000)))
    if name == "TopoAugmentedRF":
        return TopoAugmentedRF(screen.selected_indices, PILOT_TOPOLOGY_FEATURE_NAMES, trees, seed)
    raise ValueError(f"unrecognised required model: {name}")


def run_raw_sanity(config: dict) -> tuple[pd.DataFrame, dict]:
    """Run the required Raw-RF-only Maganti comparability check before the full pilot."""
    adapter = EllipticAdapter(
        config["dataset"]["data_dir"], int(config["dataset"].get("cutoff", 34)),
        bool(config["dataset"].get("verify_canonical_counts", True)),
    )
    data = adapter.load()
    split = chronological_split(data.snapshots, adapter.cutoff)
    assert_no_temporal_leakage(split, normalisation_node_ids=[node for snap in split.train for node in snap.graph.nodes])
    topology = {snapshot.timestamp: np.zeros(len(PILOT_TOPOLOGY_FEATURE_NAMES), dtype=float) for snapshot in data.snapshots}
    train, test = _node_batch(data, split.train, topology), _node_batch(data, split.test, topology)
    rows = []
    for seed in config["seeds"]:
        model = RawFeatureRandomForest(int(config["models_config"].get("trees", 300)), int(seed)).fit(train, adapter.cutoff)
        predicted = model.predict(test)
        rows.append({"model": "RawFeatureRandomForest", "seed": int(seed), "f1": float(f1_score(test.labels, predicted, zero_division=0)), "precision": float(precision_score(test.labels, predicted, zero_division=0)), "recall": float(recall_score(test.labels, predicted, zero_division=0))})
    per_seed = pd.DataFrame(rows)
    mean, low, high = bootstrap_mean_ci(per_seed.f1.to_numpy(), draws=int(config["bootstrap"]["draws"]))
    sanity = config["sanity"]
    reference, tolerance = float(sanity.get("reference_f1", 0.821)), float(sanity.get("tolerance", 0.02))
    close = abs(mean - reference) <= tolerance
    def balance(values: np.ndarray) -> dict[str, int]:
        return {"licit": int((values == 0).sum()), "illicit": int((values == 1).sum()), "total_labeled": int(len(values))}
    summary = {
        "status": "close" if close else "divergent", "reference_f1": reference, "tolerance": tolerance,
        "raw_feature_rf_f1": {"mean": mean, "bootstrap_95_ci": [low, high]},
        "plain_language": f"RawFeatureRandomForest is {'close to' if close else 'divergent from'} Maganti (2026)'s reported F1={reference:.3f} under the configured +/- {tolerance:.3f} criterion.",
        "diagnostics": {"cutoff_timestep": adapter.cutoff, "train_class_balance": balance(train.labels), "test_class_balance": balance(test.labels), "normalization": "StandardScaler fit on labelled training rows only; RandomForest is otherwise unmodified.", "dataset_rows": data.metadata},
    }
    output = Path(sanity["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(output / "per_seed.csv", index=False)
    pd.DataFrame([{"model": "RawFeatureRandomForest", "f1_mean": mean, "f1_ci_low": low, "f1_ci_high": high, "runs": len(per_seed)}]).to_csv(output / "metrics.csv", index=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return per_seed, summary


def _assert_sanity_gate(config: dict) -> None:
    if not config.get("sanity_gate", True):
        return
    summary_path = Path(config["sanity"]["output_dir"]) / "summary.json"
    if not summary_path.exists():
        raise RuntimeError(f"sanity gate is enabled but {summary_path} is missing; run atct-elliptic-sanity first")
    if json.loads(summary_path.read_text()).get("status") != "close":
        raise RuntimeError("sanity gate failed: RawFeatureRandomForest is divergent from the configured reference; full pilot was not run")


def run_pilot(config: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    requested = tuple(config["models"])
    if set(requested) != set(REQUIRED_MODELS):
        raise ValueError(f"all four named baselines are mandatory: {REQUIRED_MODELS}")
    _assert_sanity_gate(config)
    adapter = EllipticAdapter(config["dataset"]["data_dir"], int(config["dataset"].get("cutoff", 34)), bool(config["dataset"].get("verify_canonical_counts", True)))
    data = adapter.load()
    split = chronological_split(data.snapshots, adapter.cutoff)
    assert_no_temporal_leakage(split, normalisation_node_ids=[node for snap in split.train for node in snap.graph.nodes])
    per_seed_rows: list[dict[str, object]] = []
    timestep_rows: list[dict[str, object]] = []
    causal_logs: list[dict[str, object]] = []
    # Causal selection is fit once on the unperturbed training prefix. Applying the
    # resulting selector to shuffled/removed graph controls prevents ablation labels from
    # changing the feature-selection rule and avoids redundant Granger regressions.
    base_train_snapshots = _graph_variant(split.train, "none", 0)
    _, base_screen = _screen_topology(data, base_train_snapshots, float(config["causal"]["p_value"]), int(config["causal"]["max_lag"]))
    for seed in config["seeds"]:
        raw_prediction_cache: dict[str, tuple[np.ndarray, list[int]]] = {}
        for ablation in config["ablations"]:
            train_snapshots = _graph_variant(split.train, ablation, int(seed))
            test_snapshots = _graph_variant(split.test, ablation, int(seed))
            train_topology = {snapshot.timestamp: pilot_topology_features(snapshot.graph) for snapshot in train_snapshots}
            screen = base_screen
            all_topology = {**train_topology, **{snap.timestamp: pilot_topology_features(snap.graph) for snap in test_snapshots}}
            train_batch = _node_batch(data, train_snapshots, all_topology)
            test_batch = _node_batch(data, test_snapshots, all_topology)
            for record in screen.log:
                causal_logs.append({"seed": seed, "ablation": ablation, **record})
            for name in requested:
                reusable = name in {"RawFeatureRandomForest", "AdaptiveRFDrift"}
                if reusable and name in raw_prediction_cache:
                    cached_prediction, cached_events = raw_prediction_cache[name]
                    prediction, drift_events = cached_prediction.copy(), list(cached_events)
                    model = None
                else:
                    model = _instantiate(name, config, int(seed), screen).fit(train_batch, adapter.cutoff)
                    prediction = model.predict_stream(test_batch) if isinstance(model, AdaptiveRFDrift) else model.predict(test_batch)
                    drift_events = list(getattr(model, "drift_events", []))
                    if reusable:
                        raw_prediction_cache[name] = (prediction.copy(), drift_events)
                per_seed_rows.append({
                    "model": name, "ablation": ablation, "seed": int(seed), "f1": float(f1_score(test_batch.labels, prediction, zero_division=0)),
                    "precision": float(precision_score(test_batch.labels, prediction, zero_division=0)), "recall": float(recall_score(test_batch.labels, prediction, zero_division=0)),
                    "n_test_labeled": len(test_batch.labels), "topology_features_selected": len(screen.selected_indices),
                    "drift_events": ";".join(map(str, drift_events)),
                })
                for row in per_timestep_binary_metrics(test_batch.timestamps, test_batch.labels, prediction):
                    timestep_rows.append({"model": name, "ablation": ablation, "seed": int(seed), **row})
                del model, prediction
                gc.collect()
            del train_batch, test_batch, train_snapshots, test_snapshots, train_topology, all_topology, screen
            gc.collect()
    per_seed = pd.DataFrame(per_seed_rows)
    metrics = per_seed.groupby(["model", "ablation"], as_index=False).agg(f1_mean=("f1", "mean"), f1_std=("f1", "std"), precision_mean=("precision", "mean"), recall_mean=("recall", "mean"), runs=("seed", "count"))
    none = per_seed[per_seed.ablation == "none"].pivot(index="seed", columns="model", values="f1")
    top, raw = none["TopoAugmentedRF"].to_numpy(), none["RawFeatureRandomForest"].to_numpy()
    delta, low, high = paired_bootstrap_delta(top, raw, seed=0, draws=int(config["bootstrap"]["draws"]))
    summary = {
        "dataset": "Elliptic", "cutoff_timestep": adapter.cutoff, "dataset_rows": data.metadata, "models": list(REQUIRED_MODELS), "ablations": list(config["ablations"]),
        "topo_minus_raw_f1": {"mean": delta, "paired_bootstrap_95_ci": [low, high]},
        "plain_language": "TopoAugmentedRF exceeds RawFeatureRandomForest on the sampled seeds." if delta > 0 else "TopoAugmentedRF does not exceed RawFeatureRandomForest on the sampled seeds.",
        "causal_screen": "Each causal_screen row records whether a topology descriptor was retained; unselected descriptors are excluded from TopoAugmentedRF.",
    }
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output / "metrics.csv", index=False)
    per_seed.to_csv(output / "per_seed.csv", index=False)
    pd.DataFrame(timestep_rows).to_csv(output / "per_timestep.csv", index=False)
    pd.DataFrame(causal_logs).to_csv(output / "causal_screen.csv", index=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return metrics, per_seed, summary
