"""Unsupervised distribution-shift monitors for temporal descriptors."""

from __future__ import annotations

import numpy as np


def _distribution(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    counts, _ = np.histogram(values, bins=edges)
    p = counts.astype(float) + 1e-9
    return p / p.sum()


def jensen_shannon(reference: np.ndarray, recent: np.ndarray, bins: int = 16) -> float:
    """Mean feature-wise Jensen-Shannon distance; uses reference-defined bins."""
    reference, recent = np.asarray(reference, float), np.asarray(recent, float)
    if reference.ndim == 1:
        reference, recent = reference[:, None], recent[:, None]
    distances = []
    for col in range(reference.shape[1]):
        lo, hi = reference[:, col].min(), reference[:, col].max()
        if np.isclose(lo, hi):
            lo, hi = lo - 0.5, hi + 0.5
        edges = np.linspace(lo, hi, bins + 1)
        p, q = _distribution(reference[:, col], edges), _distribution(recent[:, col], edges)
        midpoint = (p + q) / 2
        js = 0.5 * (np.sum(p * np.log(p / midpoint)) + np.sum(q * np.log(q / midpoint)))
        distances.append(float(np.sqrt(max(js, 0))))
    return float(np.mean(distances))


class DriftMonitor:
    def __init__(self, reference_window: int, recent_window: int, threshold: float):
        self.reference_window = reference_window
        self.recent_window = recent_window
        self.threshold = threshold
        self.history: list[np.ndarray] = []

    def update(self, features: np.ndarray) -> tuple[bool, float]:
        self.history.append(np.asarray(features, dtype=float))
        needed = self.reference_window + self.recent_window
        if len(self.history) < needed:
            return False, 0.0
        data = np.vstack(self.history[-needed:])
        score = jensen_shannon(data[: self.reference_window], data[self.reference_window :])
        return score >= self.threshold, score


class DDMDetector:
    """Dependency-free Drift Detection Method monitor for labelled prediction errors."""

    def __init__(self, warning_level: float = 2.0, drift_level: float = 3.0, min_instances: int = 30):
        self.warning_level = warning_level
        self.drift_level = drift_level
        self.min_instances = min_instances
        self.reset()

    def reset(self) -> None:
        self.count = 0
        self.error_rate = 0.0
        self.minimum = float("inf")
        self.minimum_std = float("inf")

    def update(self, error: int | bool) -> tuple[bool, bool]:
        self.count += 1
        self.error_rate += (float(error) - self.error_rate) / self.count
        std = np.sqrt(self.error_rate * (1 - self.error_rate) / self.count)
        value = self.error_rate + std
        if value < self.minimum + self.minimum_std:
            self.minimum, self.minimum_std = self.error_rate, std
        if self.count < self.min_instances or not np.isfinite(self.minimum_std):
            return False, False
        warning = value > self.minimum + self.warning_level * self.minimum_std
        drift = value > self.minimum + self.drift_level * self.minimum_std
        return warning, drift


def inject_synthetic_drift(features: np.ndarray, labels: np.ndarray, timestep: int, inject_at: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Inject a reproducible late-cluster illicit pattern for drift-detector validation.

    Rows are assumed ordered by timestep. After `inject_at`, positive examples are sampled
    from the later positive cluster and replace a deterministic share of existing positives.
    This utility is for detector-delay measurements, never for the primary real-data score.
    """
    x, y, t = np.asarray(features, float).copy(), np.asarray(labels, int).copy(), np.asarray(timestep)
    rng = np.random.default_rng(seed)
    donor = np.flatnonzero((t > inject_at) & (y == 1))
    recipients = np.flatnonzero((t >= inject_at) & (y == 1))
    if not len(donor) or not len(recipients):
        return x, y
    chosen = rng.choice(donor, size=len(recipients), replace=True)
    x[recipients] = x[chosen]
    return x, y
