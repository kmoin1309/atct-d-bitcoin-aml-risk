"""Transparent training-prefix screening; not a substitute for causal identification."""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass
from contextlib import redirect_stdout
from io import StringIO



def lagged_correlation_screen(features: np.ndarray, target: np.ndarray, lag: int = 1, top_k: int = 6) -> np.ndarray:
    """Select descriptors by absolute correlation with next-period target on train data."""
    x, y = np.asarray(features, float), np.asarray(target, float)
    if len(x) <= lag:
        raise ValueError("insufficient observations for requested lag")
    scores = []
    for j in range(x.shape[1]):
        a, b = x[:-lag, j], y[lag:]
        score = 0.0 if np.std(a) == 0 or np.std(b) == 0 else abs(float(np.corrcoef(a, b)[0, 1]))
        scores.append(score)
    return np.asarray(sorted(np.argsort(scores)[-top_k:]), dtype=int)


@dataclass(frozen=True)
class CausalScreenResult:
    selected_indices: np.ndarray
    log: list[dict[str, object]]


def _granger_pvalue(feature: np.ndarray, target: np.ndarray, max_lag: int) -> float:
    """Return the smallest SSR-F-test p-value for feature -> target, or NaN."""
    from statsmodels.tsa.stattools import grangercausalitytests

    if len(feature) <= 2 * max_lag + 4 or np.std(feature) == 0 or np.std(target) == 0:
        return float("nan")
    try:
        # statsmodels prints every test table unless verbose=False. Keep the pilot's
        # result artifact as the only output while preserving the same SSR-F tests.
        with redirect_stdout(StringIO()):
            tests = grangercausalitytests(np.column_stack((target, feature)), maxlag=max_lag, verbose=False)
        return float(min(result[0]["ssr_ftest"][1] for result in tests.values()))
    except (ValueError, np.linalg.LinAlgError):
        return float("nan")


def _normalise(series: np.ndarray) -> np.ndarray:
    deviation = float(np.std(series))
    return np.zeros_like(series, dtype=float) if deviation == 0 else (series - np.mean(series)) / deviation


def granger_screen(
    features: np.ndarray,
    fraud_rate: np.ndarray,
    feature_names: tuple[str, ...],
    p_value: float = 0.05,
    max_lag: int = 2,
    multiple_testing: str = "none",
) -> CausalScreenResult:
    """ADF + dual-scale Granger screen, intended to be fit on training timesteps only.

    A feature is retained when either its normalized level series or its differenced series
    Granger-predicts the snapshot fraud rate. Supports optional Benjamini-Hochberg FDR correction.
    The log is part of the experiment artefact: dropped features are never silent.
    """
    from statsmodels.tsa.stattools import adfuller

    x, y = np.asarray(features, float), np.asarray(fraud_rate, float)
    if x.ndim != 2 or x.shape[0] != len(y) or x.shape[1] != len(feature_names):
        raise ValueError("features, fraud rate, and feature names have incompatible shapes")

    raw_results = []
    for index, name in enumerate(feature_names):
        series = x[:, index]
        try:
            adf_p = float(adfuller(series, autolag="AIC")[1]) if np.std(series) else 1.0
        except (ValueError, np.linalg.LinAlgError):
            adf_p = 1.0
        normalized = _normalise(series)
        differenced = np.diff(series)
        normalized_p = _granger_pvalue(normalized, y, max_lag)
        differenced_p = _granger_pvalue(_normalise(differenced), y[1:], max_lag)

        min_p = 1.0
        if np.isfinite(normalized_p):
            min_p = min(min_p, normalized_p)
        if np.isfinite(differenced_p):
            min_p = min(min_p, differenced_p)

        raw_results.append({
            "index": index,
            "name": name,
            "adf_p": adf_p,
            "normalized_p": normalized_p,
            "differenced_p": differenced_p,
            "min_p": min_p,
        })

    m = len(feature_names)
    selected_set = set()

    if multiple_testing == "bh_fdr":
        # Benjamini-Hochberg procedure
        sorted_by_p = sorted(raw_results, key=lambda r: r["min_p"])
        max_k = -1
        for k_idx, item in enumerate(sorted_by_p, start=1):
            threshold_k = (k_idx / m) * p_value
            if item["min_p"] <= threshold_k:
                max_k = k_idx
        if max_k != -1:
            for item in sorted_by_p[:max_k]:
                selected_set.add(item["index"])
    elif multiple_testing == "none":
        for item in raw_results:
            if (np.isfinite(item["normalized_p"]) and item["normalized_p"] <= p_value) or (
                np.isfinite(item["differenced_p"]) and item["differenced_p"] <= p_value
            ):
                selected_set.add(item["index"])
    else:
        raise ValueError(f"unknown multiple_testing method: {multiple_testing}; expected 'none' or 'bh_fdr'")

    selected, log = [], []
    for item in raw_results:
        index, name = item["index"], item["name"]
        keep = index in selected_set
        if keep:
            selected.append(index)

        reasons = []
        if item["adf_p"] > p_value:
            reasons.append("non_stationary; differenced test applied")
        if not keep:
            reasons.append(
                "failed FDR threshold" if multiple_testing == "bh_fdr" else "failed normalized and differenced Granger threshold"
            )
        log.append({
            "feature": name,
            "adf_p_value": item["adf_p"],
            "normalized_granger_p_value": item["normalized_p"],
            "differenced_granger_p_value": item["differenced_p"],
            "min_granger_p_value": item["min_p"],
            "selected": keep,
            "reason": "; ".join(reasons) or "passed Granger screen",
        })

    return CausalScreenResult(np.asarray(selected, dtype=int), log)


def granger_screen_strict(
    features: np.ndarray,
    target: np.ndarray,
    feature_names: tuple[str, ...],
    lag: int = 2,
    alpha: float = 0.05,
    adf_alpha: float = 0.05,
) -> CausalScreenResult:
    """Pre-specified single-rule ADF-gated Granger screening at one fixed lag with BH-FDR.

    Eliminates within-feature hidden multiplicity: for each descriptor j, ADF determines a
    single transformation (level if p_ADF < adf_alpha, else first-difference applied jointly to
    feature and target), followed by a single bivariate SSR F-test at fixed `lag`, and
    Benjamini-Hochberg FDR adjustment across the m single p-values.
    """
    from statsmodels.stats.multitest import multipletests
    from statsmodels.tsa.stattools import adfuller, grangercausalitytests

    x = np.asarray(features, dtype=float)
    y = np.asarray(target, dtype=float)
    if x.ndim != 2 or x.shape[0] != len(y) or x.shape[1] != len(feature_names):
        raise ValueError("features, target, and feature_names have incompatible shapes")
    if lag < 1:
        raise ValueError("lag must be >= 1")

    rows: list[dict[str, object]] = []
    for j, name in enumerate(feature_names):
        series = x[:, j]
        if np.std(series) == 0.0:
            adf_p = 1.0
            transform = "constant"
            f_stat = float("nan")
            p_val = 1.0
        else:
            try:
                adf_p = float(adfuller(series, autolag="AIC")[1])
            except (ValueError, np.linalg.LinAlgError):
                adf_p = 1.0
            if adf_p >= adf_alpha:
                transform = "diff"
                x_test = np.diff(series)
                y_test = np.diff(y)
            else:
                transform = "level"
                x_test = series
                y_test = y

            if len(x_test) <= 2 * lag + 4 or np.std(x_test) == 0.0 or np.std(y_test) == 0.0:
                f_stat = float("nan")
                p_val = 1.0
            else:
                try:
                    with redirect_stdout(StringIO()):
                        tests = grangercausalitytests(
                            np.column_stack((_normalise(y_test), _normalise(x_test))),
                            maxlag=[lag],
                        )
                    f_raw, p_raw, _, _ = tests[lag][0]["ssr_ftest"]
                    f_stat = float(f_raw)
                    p_val = float(p_raw) if np.isfinite(p_raw) else 1.0
                except (ValueError, np.linalg.LinAlgError):
                    f_stat = float("nan")
                    p_val = 1.0

        rows.append({
            "feature": name,
            "adf_p": adf_p,
            "transform": transform,
            "lag": int(lag),
            "f_stat": f_stat,
            "p_value": p_val,
        })

    raw_p = np.asarray([float(r["p_value"]) for r in rows], dtype=float)
    reject_bh, q_values, _, _ = multipletests(raw_p, alpha=alpha, method="fdr_bh")

    selected_bh_indices: list[int] = []
    for idx, (row, rej, q_val) in enumerate(zip(rows, reject_bh, q_values)):
        sel_unadj = bool(np.isfinite(row["p_value"]) and float(row["p_value"]) < alpha)
        sel_bh = bool(rej)
        row["q_value"] = float(q_val)
        row["selected_unadjusted"] = sel_unadj
        row["selected_bh"] = sel_bh
        if sel_bh:
            selected_bh_indices.append(idx)

    return CausalScreenResult(np.asarray(selected_bh_indices, dtype=int), rows)

