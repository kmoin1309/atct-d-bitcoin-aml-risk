"""Leakage-safe adapter for the public Elliptic Bitcoin transaction dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from ..types import GraphSnapshot


LABEL_MAP = {"1": 1, "2": 0}
ALLOWED_CLASS_VALUES = frozenset({"1", "2", "unknown"})
CANONICAL_COUNTS = {"features": 203_769, "edges": 234_355, "timesteps": 49, "raw_features": 165}


@dataclass
class EllipticData:
    snapshots: list[GraphSnapshot]
    raw_features: pd.DataFrame
    labels: pd.Series
    metadata: dict[str, int]


class EllipticAdapter:
    """Read standard Elliptic CSV files without converting unknown labels to negatives.

    Expected filenames are `elliptic_txs_features.csv`, `elliptic_txs_edgelist.csv`, and
    `elliptic_txs_classes.csv`. A small headered stand-in may use the same schema. The
    documented full dataset has 49 timesteps, 203,769 transactions, 234,355 edges, and
    165 raw feature columns (excluding transaction id and timestep).
    """

    def __init__(self, data_dir: str | Path, cutoff: int = 34, verify_canonical_counts: bool = True):
        self.data_dir = Path(data_dir)
        self.cutoff = cutoff
        self.verify_canonical_counts = verify_canonical_counts

    @staticmethod
    def _read_csv(path: Path, names: list[str] | None = None) -> pd.DataFrame:
        if not path.exists():
            raise FileNotFoundError(f"Elliptic input not found: {path}")
        raw = pd.read_csv(path, header=None)
        # Kaggle headers are `txId,class` and `txId1,txId2`; the feature file is
        # intentionally handled separately because it has no header at all.
        if names and str(raw.iloc[0, 0]).strip().lower() in {"txid", "tx_id", "txid1", "source"}:
            raw = raw.iloc[1:].reset_index(drop=True)
        if names and raw.shape[1] == len(names):
            raw.columns = names
        return raw

    def load(self) -> EllipticData:
        features_path = self.data_dir / "elliptic_txs_features.csv"
        edges_path = self.data_dir / "elliptic_txs_edgelist.csv"
        labels_path = self.data_dir / "elliptic_txs_classes.csv"
        # Kaggle's `elliptic_txs_features.csv` deliberately has *no header*. Do not reuse
        # the header-detection branch used by the edge and class files below.
        with features_path.open("rb") as handle:
            feature_column_count = handle.readline().count(b",") + 1
        if feature_column_count < 3:
            raise ValueError("features CSV must contain transaction id, timestep, and at least one raw feature")
        feature_columns = [f"raw_{index:03d}" for index in range(feature_column_count - 2)]
        # Read identifiers/timestamps and numeric features separately. Reading the mixed
        # 203,769 x 167 table first and then coercing it duplicates several hundred MB.
        identifiers = pd.read_csv(features_path, header=None, usecols=[0, 1], names=["tx_id", "timestep"], dtype={"tx_id": "string", "timestep": "int16"})
        values = pd.read_csv(features_path, header=None, usecols=list(range(2, feature_column_count)), names=feature_columns, dtype=np.float32)
        if len(identifiers) != len(values):
            raise ValueError(f"feature identifier/value row mismatch: {len(identifiers)} != {len(values)}")
        ids = identifiers["tx_id"].astype(str).to_numpy()
        raw_features = values
        raw_features.index = ids
        timestamps = pd.Series(identifiers["timestep"].to_numpy(), index=ids, name="timestep")

        class_table = self._read_csv(labels_path, ["tx_id", "class"])
        class_table.tx_id = class_table.tx_id.astype(str)
        class_values = class_table["class"].astype(str).str.strip().str.lower()
        unexpected = sorted(set(class_values) - ALLOWED_CLASS_VALUES)
        if unexpected:
            raise ValueError(f"unexpected Elliptic class label(s): {unexpected}; expected only '1', '2', or 'unknown'")
        mapped = class_values.map(LABEL_MAP)
        labels = pd.Series(mapped.to_numpy(dtype=float), index=class_table.tx_id, name="label").reindex(raw_features.index)

        edge_table = self._read_csv(edges_path, ["source", "target"])
        edge_table.source, edge_table.target = edge_table.source.astype(str), edge_table.target.astype(str)
        edge_file_rows = len(edge_table)
        known_nodes = set(raw_features.index)
        edge_table = edge_table[edge_table.source.isin(known_nodes) & edge_table.target.isin(known_nodes)]
        source_time = edge_table.source.map(timestamps)
        target_time = edge_table.target.map(timestamps)
        edge_table = edge_table.assign(_source_time=source_time, _target_time=target_time)
        metadata = {
            "feature_rows": int(len(identifiers)), "class_rows": int(len(class_table)), "edge_rows": int(edge_file_rows), "valid_edge_rows": int(len(edge_table)),
            "timesteps": int(timestamps.nunique()), "raw_feature_columns": int(len(feature_columns)),
        }
        if self.verify_canonical_counts:
            discrepancies = {
                name: (metadata[key], expected)
                for name, key, expected in (
                    ("nodes", "feature_rows", CANONICAL_COUNTS["features"]),
                    ("class rows", "class_rows", CANONICAL_COUNTS["features"]),
                    ("edges", "edge_rows", CANONICAL_COUNTS["edges"]),
                    ("timesteps", "timesteps", CANONICAL_COUNTS["timesteps"]),
                    ("raw feature columns", "raw_feature_columns", CANONICAL_COUNTS["raw_features"]),
                )
                if metadata[key] != expected
            }
            if discrepancies:
                details = "; ".join(f"{name}: got {actual}, expected {expected}" for name, (actual, expected) in discrepancies.items())
                raise ValueError(f"input is not the canonical Kaggle Elliptic release; stopping before modelling ({details})")
        snapshots: list[GraphSnapshot] = []
        for timestep in sorted(timestamps.unique()):
            node_ids = timestamps[timestamps == timestep].index.tolist()
            # Each edge enters at the later endpoint's timestep. This creates a temporal
            # graph without ever exposing a future transaction to an earlier snapshot.
            period_edges = edge_table[(edge_table["_source_time"].le(timestep)) & (edge_table["_target_time"].le(timestep)) & (edge_table[["_source_time", "_target_time"]].max(axis=1) == timestep)]
            node_set = set(node_ids) | set(period_edges.source) | set(period_edges.target)
            graph = nx.DiGraph(timestep=int(timestep))
            graph.add_nodes_from((node, {"timestep": int(timestamps.loc[node])}) for node in node_set)
            graph.add_edges_from((row.source, row.target, {"weight": 1.0}) for row in period_edges.itertuples(index=False))
            known = labels.reindex(node_ids).dropna()
            period_label = int(known.mean() >= 0.5) if len(known) else None
            snapshots.append(GraphSnapshot(timestamp=int(timestep), graph=graph, label=period_label))
        return EllipticData(snapshots=snapshots, raw_features=raw_features, labels=labels, metadata=metadata)
