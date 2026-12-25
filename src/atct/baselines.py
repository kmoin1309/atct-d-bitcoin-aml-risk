"""The four mandatory ATCT-D baselines; never evaluate the proposed model alone."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

from .drift import DDMDetector
from .protocol import assert_fit_timestamps

# Canonical Elliptic feature family slices (after removing txId and timestep):
# Weber et al. (2019) report 94 local features (including timestep) + 72 1-hop aggregates = 166.
# Excluding timestep leaves 93 local transaction attributes + 72 aggregated neighborhood attributes = 165.
LOCAL_FEATURE_SLICE = slice(0, 93)
AGG_FEATURE_SLICE = slice(93, 165)


def select_feature_family(raw: np.ndarray, family: str) -> np.ndarray:
    """Slice 165-feature Elliptic matrix into 'local' (93), 'agg' (72), or 'full' (165)."""
    arr = np.asarray(raw, dtype=float)
    if family == "full":
        return arr
    if family == "local":
        if arr.shape[1] < 93:
            raise ValueError(f"expected >= 93 columns for 'local' slice, got {arr.shape[1]}")
        return arr[:, LOCAL_FEATURE_SLICE]
    if family == "agg":
        if arr.shape[1] < 165:
            raise ValueError(f"expected >= 165 columns for 'agg' slice, got {arr.shape[1]}")
        return arr[:, AGG_FEATURE_SLICE]
    raise ValueError(f"unknown feature family: {family}; expected 'local', 'agg', or 'full'")


@dataclass(frozen=True)
class NodeBatch:
    node_ids: np.ndarray
    timestamps: np.ndarray
    raw: np.ndarray
    topology: np.ndarray
    labels: np.ndarray
    graphs: dict[int, nx.DiGraph]


def _rf(trees: int, seed: int) -> RandomForestClassifier:
    # Set n_jobs=1 for strict deterministic reproducibility across platforms and runs.
    return RandomForestClassifier(n_estimators=trees, random_state=seed, class_weight="balanced_subsample", n_jobs=1, min_samples_leaf=2)


class RawFeatureRandomForest:
    name = "RawFeatureRandomForest"

    def __init__(self, trees: int = 300, seed: int = 0):
        self.model = _rf(trees, seed)
        self.scaler = StandardScaler()
        self.feature_names: tuple[str, ...] = ()

    def fit(self, batch: NodeBatch, cutoff: int) -> "RawFeatureRandomForest":
        assert_fit_timestamps(batch.timestamps, cutoff, self.name)
        self.scaler.fit(batch.raw)
        self.model.fit(self.scaler.transform(batch.raw), batch.labels)
        self.feature_names = tuple(f"raw_{i:03d}" for i in range(batch.raw.shape[1]))
        return self

    def predict_proba(self, batch: NodeBatch) -> np.ndarray:
        return self.model.predict_proba(self.scaler.transform(batch.raw))[:, 1].astype(float)

    def predict(self, batch: NodeBatch) -> np.ndarray:
        return self.model.predict(self.scaler.transform(batch.raw)).astype(int)


class MagantiGraphSAGE(nn.Module):
    """PyTorch Geometric GraphSAGE architecture matching Maganti (2026).
    
    Architecture: Linear(165->256) -> 3x[SAGEConv + BatchNorm + ReLU + Dropout(0.5)] -> Linear(256->3)
    Total parameters: 438,787.
    """
    def __init__(self, in_channels: int = 165, hidden_channels: int = 256, out_channels: int = 3, dropout: float = 0.5):
        super().__init__()
        self.in_proj = nn.Linear(in_channels, hidden_channels)
        self.conv1 = SAGEConv(hidden_channels, hidden_channels, aggr="mean")
        self.bn1 = nn.BatchNorm1d(hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels, aggr="mean")
        self.bn2 = nn.BatchNorm1d(hidden_channels)
        self.conv3 = SAGEConv(hidden_channels, hidden_channels, aggr="mean")
        self.bn3 = nn.BatchNorm1d(hidden_channels)
        self.out_proj = nn.Linear(hidden_channels, out_channels)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.in_proj(x)
        
        x = self.conv1(x, edge_index)
        x = self.bn1(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        x = self.conv2(x, edge_index)
        x = self.bn2(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        x = self.conv3(x, edge_index)
        x = self.bn3(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        return self.out_proj(x)


class GraphSAGEStrict:
    """Strict-inductive PyTorch Geometric GraphSAGE matching Maganti (2026).

    Full-batch training over temporal graph snapshots with AdamW, CosineAnnealingLR,
    gradient clipping (max_norm=1.0), and inverse-frequency class weighting with 20-epoch warmup.
    Executes strictly on CPU (device='cpu') to guarantee reproducible message passing.
    """

    name = "GraphSAGEStrict"

    def __init__(self, seed: int = 0, max_iter: int | None = None, epochs: int = 200, lr: float = 1e-3, weight_decay: float = 5e-4):
        self.seed = seed
        self.epochs = max_iter if max_iter is not None else epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.device = torch.device("cpu")
        self.scaler = StandardScaler()
        self.model: MagantiGraphSAGE | None = None

    def _build_snapshot_pyg_data(self, graph: nx.DiGraph, node_raw_lookup: dict[str, np.ndarray], in_channels: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
        snapshot_nodes = list(graph.nodes)
        node2idx = {str(node): i for i, node in enumerate(snapshot_nodes)}

        raw_list = [
            node_raw_lookup[str(node)] if str(node) in node_raw_lookup else np.zeros(in_channels, dtype=float)
            for node in snapshot_nodes
        ]
        raw_arr = np.vstack(raw_list) if raw_list else np.empty((0, in_channels), dtype=float)
        scaled_arr = self.scaler.transform(raw_arr) if len(raw_arr) else raw_arr
        x_tensor = torch.tensor(scaled_arr, dtype=torch.float32, device=self.device)

        src_list, dst_list = [], []
        for u, v in graph.edges:
            su, sv = str(u), str(v)
            if su in node2idx and sv in node2idx:
                iu, iv = node2idx[su], node2idx[sv]
                src_list.extend([iu, iv])
                dst_list.extend([iv, iu])

        if src_list:
            edge_index = torch.tensor([src_list, dst_list], dtype=torch.long, device=self.device)
        else:
            edge_index = torch.empty((2, 0), dtype=torch.long, device=self.device)

        return x_tensor, edge_index, node2idx

    def fit(self, batch: NodeBatch, cutoff: int) -> "GraphSAGEStrict":
        assert_fit_timestamps(batch.timestamps, cutoff, self.name)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        self.scaler.fit(batch.raw)
        in_channels = batch.raw.shape[1]
        self.in_channels = in_channels

        node_raw_lookup = {str(nid): batch.raw[i] for i, nid in enumerate(batch.node_ids)}
        node_label_lookup = {str(nid): int(batch.labels[i]) for i, nid in enumerate(batch.node_ids)}

        train_snapshots = sorted(batch.graphs.keys())
        snapshot_data = []
        for t in train_snapshots:
            graph = batch.graphs[t]
            x_tensor, edge_index, node2idx = self._build_snapshot_pyg_data(graph, node_raw_lookup, in_channels)
            y_list = [node_label_lookup.get(str(node), -1) for node in graph.nodes]
            y_tensor = torch.tensor(y_list, dtype=torch.long, device=self.device)
            snapshot_data.append((x_tensor, edge_index, y_tensor))

        labels_array = batch.labels
        n_licit = int(np.sum(labels_array == 0))
        n_illicit = int(np.sum(labels_array == 1))
        total = n_licit + n_illicit
        w_licit = np.sqrt(total / max(n_licit, 1))
        w_illicit = np.sqrt(total / max(n_illicit, 1))
        target_weights = torch.tensor([w_licit, w_illicit], dtype=torch.float32, device=self.device)

        self.model = MagantiGraphSAGE(in_channels=in_channels, hidden_channels=256, out_channels=3, dropout=0.5).to(self.device)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.epochs, eta_min=0.0)

        best_loss = float("inf")
        best_state = None
        patience = 40
        patience_counter = 0

        for epoch in range(self.epochs):
            self.model.train()
            alpha = min(1.0, (epoch + 1) / 20.0)
            weight_e = (1.0 - alpha) * torch.ones(2, device=self.device) + alpha * target_weights
            criterion = nn.CrossEntropyLoss(weight=weight_e)

            epoch_loss = 0.0
            total_samples = 0

            optimizer.zero_grad()
            for x_t, edge_index_t, y_t in snapshot_data:
                mask = (y_t != -1)
                if not mask.any():
                    continue
                logits = self.model(x_t, edge_index_t)
                loss = criterion(logits[mask, :2], y_t[mask])
                loss.backward()
                epoch_loss += loss.item() * int(mask.sum())
                total_samples += int(mask.sum())

            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            avg_loss = epoch_loss / max(total_samples, 1)
            if avg_loss < best_loss - 1e-4:
                best_loss = avg_loss
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.eval()
        return self

    def predict(self, batch: NodeBatch) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("GraphSAGEStrict model has not been fit.")
        self.model.eval()

        node_raw_lookup = {str(nid): batch.raw[i] for i, nid in enumerate(batch.node_ids)}
        node_to_batch_idx = {str(nid): i for i, nid in enumerate(batch.node_ids)}
        predictions = np.zeros(len(batch.node_ids), dtype=int)

        in_channels = getattr(self, "in_channels", batch.raw.shape[1])
        test_snapshots = sorted(batch.graphs.keys())
        with torch.no_grad():
            for t in test_snapshots:
                graph = batch.graphs[t]
                x_tensor, edge_index, node2idx = self._build_snapshot_pyg_data(graph, node_raw_lookup, in_channels)
                if x_tensor.shape[0] == 0:
                    continue
                logits = self.model(x_tensor, edge_index)
                preds = torch.argmax(logits[:, :2], dim=1).cpu().numpy()

                for node, local_idx in node2idx.items():
                    b_idx = node_to_batch_idx.get(node)
                    if b_idx is not None:
                        predictions[b_idx] = preds[local_idx]

        return predictions


class AdaptiveRFDrift(RawFeatureRandomForest):
    """DDM-triggered, train-only-when-required Random Forest retraining control."""

    name = "AdaptiveRFDrift"

    def __init__(self, trees: int = 300, seed: int = 0, retrain_window: int = 20):
        super().__init__(trees, seed)
        self.trees, self.seed, self.retrain_window = trees, seed, retrain_window
        self.detector = DDMDetector()
        self.drift_events: list[int] = []

    def predict_stream_proba(self, batch: NodeBatch) -> tuple[np.ndarray, np.ndarray]:
        """Predict chronologically returning (preds, probs); labels update DDM post-prediction."""
        output = np.zeros(len(batch.labels), dtype=int)
        probs = np.zeros(len(batch.labels), dtype=float)
        history_x, history_y = [], []
        for timestep in sorted(np.unique(batch.timestamps)):
            mask = batch.timestamps == timestep
            sub = NodeBatch(
                batch.node_ids[mask],
                batch.timestamps[mask],
                batch.raw[mask],
                batch.topology[mask],
                batch.labels[mask],
                {int(timestep): batch.graphs[int(timestep)]},
            )
            probs[mask] = self.predict_proba(sub)
            output[mask] = (probs[mask] >= 0.5).astype(int)
            history_x.extend(batch.raw[mask])
            history_y.extend(batch.labels[mask])
            drift = any(self.detector.update(int(pred != actual))[1] for pred, actual in zip(output[mask], batch.labels[mask]))
            if drift and len(history_y) >= 4:
                recent_x = np.asarray(history_x[-self.retrain_window:])
                recent_y = np.asarray(history_y[-self.retrain_window:])
                if len(np.unique(recent_y)) > 1:
                    self.model = _rf(self.trees, self.seed + int(timestep))
                    self.model.fit(self.scaler.transform(recent_x), recent_y)
                    self.drift_events.append(int(timestep))
                    self.detector.reset()
        return output, probs

    def predict_stream(self, batch: NodeBatch) -> np.ndarray:
        """Predict chronologically; labels update DDM only after each prediction."""
        output, _ = self.predict_stream_proba(batch)
        return output


class TopoAugmentedRF(RawFeatureRandomForest):
    name = "TopoAugmentedRF"

    def __init__(self, selected_topology_indices: np.ndarray, topology_names: tuple[str, ...], trees: int = 300, seed: int = 0):
        super().__init__(trees, seed)
        self.selected_topology_indices = np.asarray(selected_topology_indices, dtype=int)
        self.topology_names = topology_names

    def _features(self, batch: NodeBatch) -> np.ndarray:
        selected = batch.topology[:, self.selected_topology_indices] if len(self.selected_topology_indices) else np.empty((len(batch.raw), 0))
        return np.hstack((batch.raw, selected))

    def fit(self, batch: NodeBatch, cutoff: int) -> "TopoAugmentedRF":
        assert_fit_timestamps(batch.timestamps, cutoff, self.name)
        features = self._features(batch)
        self.scaler.fit(features)
        self.model.fit(self.scaler.transform(features), batch.labels)
        self.feature_names = tuple(f"raw_{i:03d}" for i in range(batch.raw.shape[1])) + tuple(self.topology_names[i] for i in self.selected_topology_indices)
        return self

    def predict_proba(self, batch: NodeBatch) -> np.ndarray:
        return self.model.predict_proba(self.scaler.transform(self._features(batch)))[:, 1].astype(float)

    def predict(self, batch: NodeBatch) -> np.ndarray:
        return self.model.predict(self.scaler.transform(self._features(batch))).astype(int)


class LogisticRegressionBaseline:
    """L2-regularized Logistic Regression baseline with balanced class weights."""

    name = "LogisticRegression"

    def __init__(self, C: float = 1.0, max_iter: int = 1000, seed: int = 0):
        self.C = C
        self.max_iter = max_iter
        self.seed = seed
        self.scaler = StandardScaler()
        self.model = LogisticRegression(
            C=C,
            class_weight="balanced",
            max_iter=max_iter,
            solver="lbfgs",
            random_state=seed,
        )

    def fit(self, batch: NodeBatch, cutoff: int) -> "LogisticRegressionBaseline":
        assert_fit_timestamps(batch.timestamps, cutoff, self.name)
        self.scaler.fit(batch.raw)
        self.model.fit(self.scaler.transform(batch.raw), batch.labels)
        return self

    def predict_proba(self, batch: NodeBatch) -> np.ndarray:
        return self.model.predict_proba(self.scaler.transform(batch.raw))[:, 1].astype(float)

    def predict(self, batch: NodeBatch, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(batch) >= threshold).astype(int)


class MLPBaseline:
    """Deterministic feed-forward MLP baseline (no internal random validation split)."""

    name = "MLPBaseline"

    def __init__(
        self,
        hidden_layer_sizes: tuple[int, ...] = (128, 64),
        alpha: float = 1e-3,
        max_iter: int = 150,
        seed: int = 0,
    ):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.max_iter = max_iter
        self.seed = seed
        self.scaler = StandardScaler()
        self.model = MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            activation="relu",
            solver="adam",
            alpha=alpha,
            batch_size=256,
            learning_rate_init=1e-3,
            max_iter=max_iter,
            early_stopping=False,
            random_state=seed,
        )

    def fit(self, batch: NodeBatch, cutoff: int) -> "MLPBaseline":
        assert_fit_timestamps(batch.timestamps, cutoff, self.name)
        self.scaler.fit(batch.raw)
        self.model.fit(self.scaler.transform(batch.raw), batch.labels)
        return self

    def predict_proba(self, batch: NodeBatch) -> np.ndarray:
        return self.model.predict_proba(self.scaler.transform(batch.raw))[:, 1].astype(float)

    def predict(self, batch: NodeBatch, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(batch) >= threshold).astype(int)


class HistGradientBoostingBaseline:
    """Histogram-based Gradient Boosted Decision Tree baseline (scikit-learn GBDT)."""

    name = "HistGradientBoosting"

    def __init__(
        self,
        max_leaf_nodes: int = 31,
        l2_regularization: float = 1.0,
        learning_rate: float = 0.05,
        max_iter: int = 200,
        seed: int = 0,
    ):
        self.max_leaf_nodes = max_leaf_nodes
        self.l2_regularization = l2_regularization
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.seed = seed
        self.model = HistGradientBoostingClassifier(
            max_leaf_nodes=max_leaf_nodes,
            l2_regularization=l2_regularization,
            learning_rate=learning_rate,
            max_iter=max_iter,
            class_weight="balanced",
            early_stopping=False,
            random_state=seed,
        )

    def fit(self, batch: NodeBatch, cutoff: int) -> "HistGradientBoostingBaseline":
        assert_fit_timestamps(batch.timestamps, cutoff, self.name)
        self.model.fit(batch.raw, batch.labels)
        return self

    def predict_proba(self, batch: NodeBatch) -> np.ndarray:
        return self.model.predict_proba(batch.raw)[:, 1].astype(float)

    def predict_proba_array(self, raw: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(raw)[:, 1].astype(float)

    def predict(self, batch: NodeBatch, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(batch) >= threshold).astype(int)


class _BaseAdaptiveRF:
    """Shared chronological delayed-label prequential framework for adaptive RF controls."""

    name = "BaseAdaptiveRF"

    def __init__(self, trees: int = 300, seed: int = 0, min_samples_leaf: int = 2, label_delay: int = 1):
        if label_delay < 1:
            raise ValueError("label_delay must be >= 1")
        self.trees = trees
        self.seed = seed
        self.min_samples_leaf = min_samples_leaf
        self.label_delay = label_delay
        self.scaler = StandardScaler()
        self.model = _rf(trees, seed)
        self.model.set_params(min_samples_leaf=min_samples_leaf)
        self.retrain_events: list[int] = []
        self.last_train_size: int = 0
        self._hist_x: list[np.ndarray] = []
        self._hist_y: list[np.ndarray] = []

    def _fit_rf(self, x: np.ndarray, y: np.ndarray, seed: int) -> None:
        self.scaler = StandardScaler()
        self.scaler.fit(x)
        self.model = _rf(self.trees, seed)
        self.model.set_params(min_samples_leaf=self.min_samples_leaf)
        self.model.fit(self.scaler.transform(x), y)
        self.last_train_size = int(len(y))

    def fit(self, batch: NodeBatch, cutoff: int) -> "_BaseAdaptiveRF":
        assert_fit_timestamps(batch.timestamps, cutoff, self.name)
        self._fit_rf(batch.raw, batch.labels, self.seed)
        self._hist_x = [batch.raw.copy()]
        self._hist_y = [batch.labels.copy()]
        self.retrain_events = []
        return self

    def predict_proba_array(self, raw: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(self.scaler.transform(raw))[:, 1].astype(float)

    def _should_retrain(self, arrived: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]) -> bool:
        return bool(arrived)

    def _select_retrain_data(self) -> tuple[np.ndarray, np.ndarray]:
        return np.vstack(self._hist_x), np.concatenate(self._hist_y)

    def _after_retrain(self) -> None:
        return None

    def predict_stream_proba(
        self,
        batch: NodeBatch,
        full_stream_raw_by_t: dict[int, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[int, np.ndarray]]:
        """Chronological prequential scoring with exact integer label_delay (in snapshots)."""
        output = np.zeros(len(batch.labels), dtype=int)
        probs = np.zeros(len(batch.labels), dtype=float)
        full_probs_by_t: dict[int, np.ndarray] = {}
        pending: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
        self.retrain_events = []

        for timestep in sorted(np.unique(batch.timestamps)):
            t_int = int(timestep)
            arrived = [item for item in pending if item[0] <= t_int - self.label_delay]
            pending = [item for item in pending if item[0] > t_int - self.label_delay]
            if arrived:
                for _, x_arr, y_arr, _ in arrived:
                    self._hist_x.append(x_arr)
                    self._hist_y.append(y_arr)
                if self._should_retrain(arrived):
                    rx, ry = self._select_retrain_data()
                    if len(ry) >= 4 and len(np.unique(ry)) > 1:
                        self._fit_rf(rx, ry, self.seed + t_int)
                        self.retrain_events.append(t_int)
                        self._after_retrain()

            mask = batch.timestamps == timestep
            p_t = self.predict_proba_array(batch.raw[mask])
            pred_t = (p_t >= 0.5).astype(int)
            probs[mask] = p_t
            output[mask] = pred_t
            if full_stream_raw_by_t is not None and t_int in full_stream_raw_by_t:
                full_probs_by_t[t_int] = self.predict_proba_array(full_stream_raw_by_t[t_int])
            pending.append((t_int, batch.raw[mask].copy(), batch.labels[mask].copy(), pred_t.copy()))

        if full_stream_raw_by_t is not None:
            return output, probs, full_probs_by_t
        return output, probs


class SlidingWindowRF(_BaseAdaptiveRF):
    """Unconditional periodic sliding-window RF retraining on the most recent W labeled observations."""

    name = "SlidingWindowRF"

    def __init__(
        self,
        trees: int = 300,
        seed: int = 0,
        min_samples_leaf: int = 2,
        retrain_window: int = 5000,
        label_delay: int = 1,
    ):
        super().__init__(trees=trees, seed=seed, min_samples_leaf=min_samples_leaf, label_delay=label_delay)
        self.retrain_window = retrain_window

    def _select_retrain_data(self) -> tuple[np.ndarray, np.ndarray]:
        all_x = np.vstack(self._hist_x)
        all_y = np.concatenate(self._hist_y)
        return all_x[-self.retrain_window:], all_y[-self.retrain_window:]


class ExpandingWindowRF(_BaseAdaptiveRF):
    """Unconditional expanding-window RF retraining on all cumulative labeled observations up to t - delay."""

    name = "ExpandingWindowRF"


class WarmStartDDMRF(SlidingWindowRF):
    """DDM-triggered sliding-window RF initialized from training-period OOF error baseline."""

    name = "WarmStartDDMRF"

    def __init__(
        self,
        trees: int = 300,
        seed: int = 0,
        min_samples_leaf: int = 2,
        retrain_window: int = 5000,
        label_delay: int = 1,
        baseline_error_rate: float = 0.03,
        baseline_n: int = 200,
    ):
        super().__init__(
            trees=trees,
            seed=seed,
            min_samples_leaf=min_samples_leaf,
            retrain_window=retrain_window,
            label_delay=label_delay,
        )
        self.baseline_error_rate = float(np.clip(baseline_error_rate, 0.005, 0.49))
        self.baseline_n = max(int(baseline_n), 30)
        self.detector = DDMDetector(min_instances=30)
        self._warm_reset_detector()

    def _warm_reset_detector(self) -> None:
        self.detector.reset()
        p0 = self.baseline_error_rate
        n0 = self.baseline_n
        s0 = float(np.sqrt(p0 * (1.0 - p0) / n0))
        self.detector.count = n0
        self.detector.error_rate = p0
        self.detector.minimum = p0
        self.detector.minimum_std = s0

    def fit(self, batch: NodeBatch, cutoff: int) -> "WarmStartDDMRF":
        super().fit(batch, cutoff)
        self._warm_reset_detector()
        return self

    def _should_retrain(self, arrived: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]) -> bool:
        drift = False
        for _, _, y_arr, pred_arr in arrived:
            for pred, actual in zip(pred_arr, y_arr):
                if self.detector.update(int(pred != actual))[1]:
                    drift = True
        return drift

    def _after_retrain(self) -> None:
        self._warm_reset_detector()


def build_row_norm_adj(num_nodes: int, edge_index: torch.Tensor) -> torch.Tensor:
    """Build row-normalized COO sparse matrix A_norm matching SAGEConv(aggr='mean')."""
    if edge_index.numel() == 0 or num_nodes == 0:
        return torch.sparse_coo_tensor(
            torch.empty((2, 0), dtype=torch.long, device=edge_index.device),
            torch.empty(0, dtype=torch.float32, device=edge_index.device),
            (num_nodes, num_nodes),
        ).coalesce()
    src, dst = edge_index[0], edge_index[1]
    deg = torch.zeros(num_nodes, dtype=torch.float32, device=edge_index.device)
    deg.index_add_(0, dst, torch.ones(dst.size(0), dtype=torch.float32, device=edge_index.device))
    vals = 1.0 / deg[dst].clamp(min=1.0)
    idx = torch.stack((dst, src), dim=0)
    return torch.sparse_coo_tensor(idx, vals, (num_nodes, num_nodes)).coalesce()


class SparseMeanSAGEConv(nn.Module):
    """Exact sparse-mm equivalent of PyG SAGEConv(aggr='mean'): lin_l(mean_neigh) + lin_r(self)."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.lin_l = nn.Linear(in_channels, out_channels, bias=True)
        self.lin_r = nn.Linear(in_channels, out_channels, bias=False)

    def forward(self, x: torch.Tensor, norm_adj: torch.Tensor) -> torch.Tensor:
        neigh = torch.sparse.mm(norm_adj, x) if norm_adj._nnz() > 0 else torch.zeros_like(x)
        return self.lin_l(neigh) + self.lin_r(x)


class DirectedMeanSAGEConv(nn.Module):
    """Direction-aware GraphSAGE layer separating incoming parent and outgoing child channels."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.lin_in = nn.Linear(in_channels, out_channels, bias=True)
        self.lin_out = nn.Linear(in_channels, out_channels, bias=False)
        self.lin_self = nn.Linear(in_channels, out_channels, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        norm_adj_in: torch.Tensor,
        norm_adj_out: torch.Tensor,
    ) -> torch.Tensor:
        h_in = torch.sparse.mm(norm_adj_in, x) if norm_adj_in._nnz() > 0 else torch.zeros_like(x)
        h_out = torch.sparse.mm(norm_adj_out, x) if norm_adj_out._nnz() > 0 else torch.zeros_like(x)
        return self.lin_in(h_in) + self.lin_out(h_out) + self.lin_self(x)


class BinaryGraphSAGE(nn.Module):
    """Clean 2-class binary GraphSAGE (QRD 2027) with configurable depth and edge direction.

    Replaces the unused 3-output head from the initial baseline with Linear(hidden -> 2).
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 256,
        dropout: float = 0.5,
        num_layers: int = 3,
        direction: str = "bidirectional",
    ):
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        if direction not in {"bidirectional", "backward", "forward", "directed_dual"}:
            raise ValueError(f"unknown direction: {direction}")
        self.num_layers = num_layers
        self.direction = direction
        self.in_proj = nn.Linear(in_channels, hidden_channels)
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            conv = (
                DirectedMeanSAGEConv(hidden_channels, hidden_channels)
                if direction == "directed_dual"
                else SparseMeanSAGEConv(hidden_channels, hidden_channels)
            )
            self.layers.append(nn.ModuleDict({"conv": conv, "bn": nn.BatchNorm1d(hidden_channels)}))
        self.out_proj = nn.Linear(hidden_channels, 2)
        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor | None = None,
        norm_adj: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if norm_adj is None:
            if edge_index is None:
                raise ValueError("either edge_index or norm_adj must be provided")
            if self.direction == "directed_dual":
                rev_index = edge_index.flip(0) if edge_index.numel() else edge_index
                norm_adj = (
                    build_row_norm_adj(x.size(0), edge_index),
                    build_row_norm_adj(x.size(0), rev_index),
                )
            else:
                norm_adj = build_row_norm_adj(x.size(0), edge_index)
        x = self.in_proj(x)
        for layer in self.layers:
            if self.direction == "directed_dual":
                adj_in, adj_out = norm_adj  # type: ignore[misc]
                h = layer["conv"](x, adj_in, adj_out)
            else:
                h = layer["conv"](x, norm_adj)
            x = F.dropout(F.relu(layer["bn"](h)), p=self.dropout, training=self.training)
        return self.out_proj(x)


class GraphSAGEBinaryStrict:
    """Strict-inductive 2-class binary GraphSAGE exposing illicit risk probabilities.

    Unlabeled (`unknown`) transactions participate in graph message passing while masked
    (`y = -1`) out of supervised loss and evaluation metrics.
    """

    name = "GraphSAGEBinaryStrict"

    def __init__(
        self,
        seed: int = 0,
        epochs: int = 200,
        hidden_channels: int = 256,
        dropout: float = 0.5,
        lr: float = 1e-3,
        weight_decay: float = 5e-4,
        patience: int = 40,
        num_layers: int = 3,
        direction: str = "bidirectional",
        scaler_scope: str = "all_train_nodes",
    ):
        if direction not in {"bidirectional", "backward", "forward", "directed_dual"}:
            raise ValueError(f"unknown direction: {direction}")
        if scaler_scope not in {"all_train_nodes", "labeled_only"}:
            raise ValueError(f"unknown scaler_scope: {scaler_scope}")
        self.seed = seed
        self.epochs = epochs
        self.hidden_channels = hidden_channels
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.patience = patience
        self.num_layers = num_layers
        self.direction = direction
        self.scaler_scope = scaler_scope
        self.device = torch.device("cpu")
        self.scaler = StandardScaler()
        self.model: BinaryGraphSAGE | None = None
        self.in_channels: int = 0

    def count_parameters(self) -> int:
        if self.model is None:
            return 0
        return int(sum(p.numel() for p in self.model.parameters()))

    def _build_snapshot_pyg_data(
        self,
        graph: nx.DiGraph,
        node_raw_lookup: dict[str, np.ndarray],
        in_channels: int,
    ) -> tuple[torch.Tensor, torch.Tensor | tuple[torch.Tensor, torch.Tensor], dict[str, int]]:
        snapshot_nodes = sorted(graph.nodes, key=str)
        node2idx = {str(node): i for i, node in enumerate(snapshot_nodes)}
        raw_list = [
            node_raw_lookup[str(node)] if str(node) in node_raw_lookup else np.zeros(in_channels, dtype=float)
            for node in snapshot_nodes
        ]
        raw_arr = np.vstack(raw_list) if raw_list else np.empty((0, in_channels), dtype=float)
        scaled_arr = self.scaler.transform(raw_arr) if len(raw_arr) else raw_arr
        x_tensor = torch.tensor(scaled_arr, dtype=torch.float32, device=self.device)

        in_src, in_dst = [], []
        out_src, out_dst = [], []
        for u, v in sorted(graph.edges, key=lambda e: (str(e[0]), str(e[1]))):
            su, sv = str(u), str(v)
            if su in node2idx and sv in node2idx:
                iu, iv = node2idx[su], node2idx[sv]
                # Original UTXO edge u -> v: parent u feeds child v (causal backward look-back)
                in_src.append(iu)
                in_dst.append(iv)
                # Reverse edge v -> u: child v feeds parent u (forward intra-snapshot look-ahead)
                out_src.append(iv)
                out_dst.append(iu)

        n_nodes = len(snapshot_nodes)
        if self.direction == "directed_dual":
            ei_in = (
                torch.tensor([in_src, in_dst], dtype=torch.long, device=self.device)
                if in_src
                else torch.empty((2, 0), dtype=torch.long, device=self.device)
            )
            ei_out = (
                torch.tensor([out_src, out_dst], dtype=torch.long, device=self.device)
                if out_src
                else torch.empty((2, 0), dtype=torch.long, device=self.device)
            )
            norm_adj: torch.Tensor | tuple[torch.Tensor, torch.Tensor] = (
                build_row_norm_adj(n_nodes, ei_in),
                build_row_norm_adj(n_nodes, ei_out),
            )
        else:
            if self.direction == "bidirectional":
                src_list = [x for pair in zip(in_src, out_src) for x in pair]
                dst_list = [x for pair in zip(in_dst, out_dst) for x in pair]
            elif self.direction == "backward":
                src_list, dst_list = in_src, in_dst
            else:  # "forward"
                src_list, dst_list = out_src, out_dst

            edge_index = (
                torch.tensor([src_list, dst_list], dtype=torch.long, device=self.device)
                if src_list
                else torch.empty((2, 0), dtype=torch.long, device=self.device)
            )
            norm_adj = build_row_norm_adj(n_nodes, edge_index)
        return x_tensor, norm_adj, node2idx

    def fit(
        self,
        batch: NodeBatch,
        cutoff: int,
        all_node_raw_lookup: dict[str, np.ndarray] | None = None,
    ) -> "GraphSAGEBinaryStrict":
        assert_fit_timestamps(batch.timestamps, cutoff, self.name)
        torch.set_num_threads(1)
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        node_raw_lookup = (
            all_node_raw_lookup
            if all_node_raw_lookup is not None
            else {str(nid): batch.raw[i] for i, nid in enumerate(batch.node_ids)}
        )
        # Fit scaler strictly on training-snapshot nodes (t <= cutoff).
        if all_node_raw_lookup is not None and self.scaler_scope == "all_train_nodes":
            train_node_ids = sorted({str(n) for g in batch.graphs.values() for n in g.nodes if str(n) in all_node_raw_lookup})
            scaler_fit_arr = np.vstack([all_node_raw_lookup[nid] for nid in train_node_ids]) if train_node_ids else batch.raw
        else:
            scaler_fit_arr = batch.raw
        self.scaler.fit(scaler_fit_arr)
        in_channels = batch.raw.shape[1]
        self.in_channels = in_channels
        node_label_lookup = {str(nid): int(batch.labels[i]) for i, nid in enumerate(batch.node_ids)}

        snapshot_data = []
        for t in sorted(batch.graphs.keys()):
            graph = batch.graphs[t]
            x_tensor, norm_adj, _ = self._build_snapshot_pyg_data(graph, node_raw_lookup, in_channels)
            y_list = [node_label_lookup.get(str(node), -1) for node in sorted(graph.nodes, key=str)]
            y_tensor = torch.tensor(y_list, dtype=torch.long, device=self.device)
            snapshot_data.append((x_tensor, norm_adj, y_tensor))

        n_licit = int(np.sum(batch.labels == 0))
        n_illicit = int(np.sum(batch.labels == 1))
        total = n_licit + n_illicit
        target_weights = torch.tensor(
            [np.sqrt(total / max(n_licit, 1)), np.sqrt(total / max(n_illicit, 1))],
            dtype=torch.float32,
            device=self.device,
        )

        self.model = BinaryGraphSAGE(
            in_channels=in_channels,
            hidden_channels=self.hidden_channels,
            dropout=self.dropout,
            num_layers=self.num_layers,
            direction=self.direction,
        ).to(self.device)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(self.epochs, 1), eta_min=0.0)

        best_loss = float("inf")
        best_state = None
        patience_counter = 0

        for epoch in range(self.epochs):
            self.model.train()
            alpha = min(1.0, (epoch + 1) / 20.0)
            weight_e = (1.0 - alpha) * torch.ones(2, device=self.device) + alpha * target_weights
            criterion = nn.CrossEntropyLoss(weight=weight_e)

            epoch_loss = 0.0
            total_samples = 0
            optimizer.zero_grad()
            for x_t, norm_adj_t, y_t in snapshot_data:
                mask = y_t != -1
                if not mask.any():
                    continue
                logits = self.model(x_t, norm_adj=norm_adj_t)
                loss = criterion(logits[mask], y_t[mask])
                loss.backward()
                epoch_loss += loss.item() * int(mask.sum())
                total_samples += int(mask.sum())

            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            avg_loss = epoch_loss / max(total_samples, 1)
            if avg_loss < best_loss - 1e-4:
                best_loss = avg_loss
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.eval()
        return self

    def predict_all_nodes_proba(
        self,
        graphs: dict[int, nx.DiGraph],
        all_node_raw_lookup: dict[str, np.ndarray],
    ) -> dict[str, float]:
        """Return predicted illicit probability for every node (labeled + unknown) in graphs."""
        if self.model is None:
            raise RuntimeError("GraphSAGEBinaryStrict model has not been fit.")
        self.model.eval()
        out: dict[str, float] = {}
        with torch.no_grad():
            for t in sorted(graphs.keys()):
                graph = graphs[t]
                x_tensor, norm_adj, node2idx = self._build_snapshot_pyg_data(graph, all_node_raw_lookup, self.in_channels)
                if x_tensor.shape[0] == 0:
                    continue
                logits = self.model(x_tensor, norm_adj=norm_adj)
                p_illicit = F.softmax(logits, dim=1)[:, 1].cpu().numpy()
                for node, local_idx in node2idx.items():
                    out[node] = float(p_illicit[local_idx])
        return out

    def predict_proba(
        self,
        batch: NodeBatch,
        all_node_raw_lookup: dict[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("GraphSAGEBinaryStrict model has not been fit.")
        node_raw_lookup = (
            all_node_raw_lookup
            if all_node_raw_lookup is not None
            else {str(nid): batch.raw[i] for i, nid in enumerate(batch.node_ids)}
        )
        all_probs = self.predict_all_nodes_proba(batch.graphs, node_raw_lookup)
        return np.asarray([all_probs.get(str(nid), 0.0) for nid in batch.node_ids], dtype=float)

    def predict(
        self,
        batch: NodeBatch,
        threshold: float = 0.5,
        all_node_raw_lookup: dict[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        return (self.predict_proba(batch, all_node_raw_lookup=all_node_raw_lookup) >= threshold).astype(int)
