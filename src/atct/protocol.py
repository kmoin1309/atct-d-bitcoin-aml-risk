"""Leakage-audited chronological protocol for the Elliptic pilot.

The default cutoff (timestep 34) follows the strict-inductive setup discussed by
Maganti (2026, arXiv:2604.19514).  A test graph can be used only at inference time;
no training object may contain a node, edge, label, or normalisation statistic from the
held-out suffix.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import networkx as nx
import numpy as np

from .types import GraphSnapshot


class LeakageError(AssertionError):
    """Raised when a training artefact reaches across the chronological boundary."""


@dataclass(frozen=True)
class ChronologicalSplit:
    cutoff: int
    train: tuple[GraphSnapshot, ...]
    test: tuple[GraphSnapshot, ...]

    @property
    def train_nodes(self) -> set[str]:
        return {str(node) for snapshot in self.train for node in snapshot.graph.nodes}

    @property
    def test_nodes(self) -> set[str]:
        # A rolling/cumulative inference graph may include historical train nodes. Only a
        # node whose own timestamp lies after the cutoff is a held-out identity.
        return {
            str(node)
            for snapshot in self.test
            for node, attributes in snapshot.graph.nodes(data=True)
            if int(attributes.get("timestep", snapshot.timestamp)) > self.cutoff
        }


def chronological_split(snapshots: Iterable[GraphSnapshot], cutoff: int) -> ChronologicalSplit:
    """Split a time-ordered stream and immediately enforce node/edge isolation."""
    ordered = tuple(sorted(snapshots, key=lambda item: item.timestamp))
    if not ordered or not any(item.timestamp <= cutoff for item in ordered) or not any(item.timestamp > cutoff for item in ordered):
        raise ValueError("cutoff must leave non-empty training and test periods")
    split = ChronologicalSplit(cutoff, tuple(s for s in ordered if s.timestamp <= cutoff), tuple(s for s in ordered if s.timestamp > cutoff))
    assert_no_temporal_leakage(split)
    return split


def assert_no_temporal_leakage(split: ChronologicalSplit, training_graph: nx.DiGraph | None = None, normalisation_node_ids: Iterable[object] | None = None) -> None:
    """Reject test-period identities in any training adjacency or normalisation input."""
    overlap = split.train_nodes & split.test_nodes
    if overlap:
        raise LeakageError(f"node identities occur on both sides of the cutoff: {sorted(overlap)[:5]}")
    graph = training_graph or nx.compose_all([s.graph for s in split.train])
    bad_graph_nodes = {str(node) for node in graph.nodes} & split.test_nodes
    if bad_graph_nodes:
        raise LeakageError(f"training adjacency contains held-out nodes: {sorted(bad_graph_nodes)[:5]}")
    if normalisation_node_ids is not None:
        bad_norm_nodes = {str(node) for node in normalisation_node_ids} & split.test_nodes
        if bad_norm_nodes:
            raise LeakageError(f"normalisation saw held-out nodes: {sorted(bad_norm_nodes)[:5]}")


def assert_fit_timestamps(timestamps: Iterable[int], cutoff: int, stage: str) -> None:
    """Use before every fitted transform, selector, threshold, or classifier."""
    future = [int(t) for t in timestamps if int(t) > cutoff]
    if future:
        raise LeakageError(f"{stage} was fit with future timestep(s): {sorted(set(future))}")


def rolling_origin_splits(
    snapshots: Iterable[GraphSnapshot],
    origins: tuple[tuple[int, int], ...] = ((18, 22), (22, 26), (26, 30), (30, 34)),
) -> list[ChronologicalSplit]:
    """Construct expanding-window rolling-origin chronological validation folds."""
    ordered = tuple(sorted(snapshots, key=lambda item: item.timestamp))
    folds: list[ChronologicalSplit] = []
    for train_end, val_end in origins:
        if val_end <= train_end:
            raise ValueError(f"val_end ({val_end}) must be strictly greater than train_end ({train_end})")
        train_snaps = tuple(s for s in ordered if s.timestamp <= train_end)
        val_snaps = tuple(s for s in ordered if train_end < s.timestamp <= val_end)
        if not train_snaps or not val_snaps:
            raise ValueError(f"rolling fold ({train_end}, {val_end}) left empty train or validation split")
        fold = ChronologicalSplit(cutoff=train_end, train=train_snaps, test=val_snaps)
        assert_no_temporal_leakage(fold)
        folds.append(fold)
    return folds


def per_timestep_binary_metrics(timestamps: np.ndarray, truth: np.ndarray, predicted: np.ndarray) -> list[dict[str, float | int]]:
    """Emit window-level F1/precision/recall rather than hiding collapse in an average."""
    from sklearn.metrics import f1_score, precision_score, recall_score

    rows: list[dict[str, float | int]] = []
    for timestep in sorted(np.unique(timestamps)):
        mask = timestamps == timestep
        rows.append({
            "timestep": int(timestep),
            "n_labeled": int(mask.sum()),
            "f1": float(f1_score(truth[mask], predicted[mask], zero_division=0)),
            "precision": float(precision_score(truth[mask], predicted[mask], zero_division=0)),
            "recall": float(recall_score(truth[mask], predicted[mask], zero_division=0)),
        })
    return rows
