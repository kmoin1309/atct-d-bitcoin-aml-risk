from __future__ import annotations

import numpy as np


def paired_bootstrap_delta(a: np.ndarray, b: np.ndarray, seed: int = 0, draws: int = 5000) -> tuple[float, float, float]:
    """Mean paired difference and a non-parametric 95% bootstrap interval."""
    delta = np.asarray(a, float) - np.asarray(b, float)
    if not len(delta):
        raise ValueError("paired measurements must be non-empty")
    rng = np.random.default_rng(seed)
    samples = rng.choice(delta, size=(draws, len(delta)), replace=True).mean(axis=1)
    return float(delta.mean()), float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def bootstrap_mean_ci(values: np.ndarray, seed: int = 0, draws: int = 5000) -> tuple[float, float, float]:
    """Mean and non-parametric 95% bootstrap interval across independent seed runs."""
    values = np.asarray(values, float)
    if not len(values):
        raise ValueError("measurements must be non-empty")
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(draws, len(values)), replace=True).mean(axis=1)
    return float(values.mean()), float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def _capacity_key(rho: float) -> str:
    pct = rho * 100.0
    if abs(pct - round(pct)) < 1e-9:
        return f"{int(round(pct))}pct"
    return f"{pct:g}pct".replace(".", "p")


def calibration_curve_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> list[dict[str, float | int]]:
    """Uniform-width reliability diagram bins on [0, 1]."""
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows: list[dict[str, float | int]] = []
    for idx in range(n_bins):
        lo, hi = float(edges[idx]), float(edges[idx + 1])
        mask = (p >= lo) & (p <= hi) if idx == n_bins - 1 else (p >= lo) & (p < hi)
        count = int(mask.sum())
        rows.append({
            "bin_idx": idx,
            "bin_low": lo,
            "bin_high": hi,
            "count": count,
            "mean_prob": float(p[mask].mean()) if count else float("nan"),
            "observed_rate": float(y[mask].mean()) if count else float("nan"),
        })
    return rows


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) over uniform probability bins."""
    n = len(y_true)
    if n == 0:
        return float("nan")
    bins = calibration_curve_bins(y_true, y_prob, n_bins=n_bins)
    return float(
        sum((b["count"] / n) * abs(float(b["observed_rate"]) - float(b["mean_prob"])) for b in bins if b["count"] > 0)
    )


def binary_risk_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    capacities: tuple[float, ...] = (0.01, 0.02, 0.05),
) -> dict[str, float]:
    """Compute operational risk-screening metrics from predicted probabilities."""
    from sklearn.metrics import (
        average_precision_score,
        brier_score_loss,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    n = len(y)
    n_pos = int(y.sum())
    preds = (p >= threshold).astype(int)

    has_both = n_pos > 0 and n_pos < n
    ap = float(average_precision_score(y, p)) if n_pos > 0 else float("nan")
    roc_auc = float(roc_auc_score(y, p)) if has_both else float("nan")
    brier = float(brier_score_loss(y, p)) if n > 0 else float("nan")
    ece = expected_calibration_error(y, p, n_bins=10) if n > 0 else float("nan")

    result: dict[str, float] = {
        "n_labeled": float(n),
        "n_illicit": float(n_pos),
        "prevalence": float(n_pos / n) if n else float("nan"),
        "ap": ap,
        "roc_auc": roc_auc,
        "brier": brier,
        "ece": ece,
        "f1": float(f1_score(y, preds, zero_division=0)) if n else float("nan"),
        "precision": float(precision_score(y, preds, zero_division=0)) if n else float("nan"),
        "recall": float(recall_score(y, preds, zero_division=0)) if n else float("nan"),
        "pred_pos_rate": float(preds.mean()) if n else float("nan"),
        "mean_prob": float(p.mean()) if n else float("nan"),
    }

    # Deterministic descending rank order (tie-break by original index)
    order = np.argsort(-p, kind="mergesort")
    y_sorted = y[order]
    for rho in capacities:
        k = max(1, int(np.floor(rho * n))) if n > 0 else 0
        key = _capacity_key(rho)
        if k == 0:
            result[f"recall_at_{key}"] = float("nan")
            result[f"precision_at_{key}"] = float("nan")
        else:
            hits = float(y_sorted[:k].sum())
            result[f"recall_at_{key}"] = hits / float(n_pos) if n_pos > 0 else float("nan")
            result[f"precision_at_{key}"] = hits / float(k)
    return result


def per_timestep_risk_metrics(
    timestamps: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    capacities: tuple[float, ...] = (0.01, 0.02, 0.05),
) -> list[dict[str, float | int]]:
    """Compute operational risk metrics separately for every snapshot timestep."""
    ts = np.asarray(timestamps, dtype=int)
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    rows: list[dict[str, float | int]] = []
    for t in sorted(np.unique(ts)):
        mask = ts == t
        metrics = binary_risk_metrics(y[mask], p[mask], threshold=threshold, capacities=capacities)
        rows.append({"timestep": int(t), **metrics})
    return rows


def moving_block_bootstrap_ci(
    values: np.ndarray,
    block_size: int = 3,
    seed: int = 0,
    draws: int = 5000,
) -> tuple[float, float, float]:
    """Circular moving-block bootstrap 95% CI for temporally ordered snapshot metrics."""
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    n = len(vals)
    if n == 0:
        raise ValueError("values must contain at least one finite entry")
    b = max(1, min(int(block_size), n))
    n_blocks = int(np.ceil(n / b))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(draws, n_blocks))
    offsets = np.arange(b)
    indices = (starts[:, :, None] + offsets[None, None, :]) % n
    resampled = vals[indices.reshape(draws, n_blocks * b)[:, :n]].mean(axis=1)
    return float(vals.mean()), float(np.quantile(resampled, 0.025)), float(np.quantile(resampled, 0.975))


def paired_permutation_test(a: np.ndarray, b: np.ndarray, seed: int = 0, max_exact: int = 12) -> float:
    """Two-sided paired sign-flip permutation p-value (exact when n <= max_exact)."""
    delta = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(delta)
    if n == 0:
        raise ValueError("paired inputs must be non-empty")
    observed = abs(float(delta.mean()))
    if n <= max_exact:
        signs = np.array(np.meshgrid(*[[-1.0, 1.0]] * n)).T.reshape(-1, n)
        null_stats = np.abs((signs * delta[None, :]).mean(axis=1))
        return float(np.mean(null_stats >= observed - 1e-12))
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(10_000, n))
    null_stats = np.abs((signs * delta[None, :]).mean(axis=1))
    return float((np.sum(null_stats >= observed - 1e-12) + 1) / (len(null_stats) + 1))


def tost_equivalence(delta: np.ndarray, margin: float = 0.005, alpha: float = 0.05) -> dict[str, float | bool]:
    """Two One-Sided Tests (TOST) for practical equivalence within [-margin, +margin]."""
    from scipy import stats

    d = np.asarray(delta, dtype=float)
    n = len(d)
    if n < 2:
        raise ValueError("TOST requires at least 2 paired observations")
    mean = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(n))
    df = n - 1
    if se == 0.0:
        inside = abs(mean) < margin
        return {
            "mean": mean,
            "margin": float(margin),
            "p_lower": 0.0 if inside else 1.0,
            "p_upper": 0.0 if inside else 1.0,
            "p_tost": 0.0 if inside else 1.0,
            "equivalent": bool(inside),
            "ci90_low": mean,
            "ci90_high": mean,
        }
    t_lower = (mean - (-margin)) / se
    t_upper = (margin - mean) / se
    p_lower = float(stats.t.sf(t_lower, df=df))
    p_upper = float(stats.t.sf(t_upper, df=df))
    p_tost = max(p_lower, p_upper)
    t_crit = float(stats.t.ppf(1.0 - alpha, df=df))
    return {
        "mean": mean,
        "margin": float(margin),
        "p_lower": p_lower,
        "p_upper": p_upper,
        "p_tost": p_tost,
        "equivalent": bool(p_tost < alpha),
        "ci90_low": mean - t_crit * se,
        "ci90_high": mean + t_crit * se,
    }


def noncircular_block_bootstrap_ci(
    values: np.ndarray,
    block_size: int = 3,
    seed: int = 0,
    draws: int = 5000,
) -> tuple[float, float, float]:
    """Non-circular moving-block bootstrap 95% CI (never wraps end-of-series into start)."""
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    n = len(vals)
    if n == 0:
        raise ValueError("values must contain at least one finite entry")
    b = max(1, min(int(block_size), n))
    max_start = n - b + 1
    n_blocks = int(np.ceil(n / b))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, max_start, size=(draws, n_blocks))
    offsets = np.arange(b)
    indices = starts[:, :, None] + offsets[None, None, :]
    resampled = vals[indices.reshape(draws, n_blocks * b)[:, :n]].mean(axis=1)
    return float(vals.mean()), float(np.quantile(resampled, 0.025)), float(np.quantile(resampled, 0.975))


def unpaired_bootstrap_delta(
    a: np.ndarray,
    b: np.ndarray,
    seed: int = 0,
    draws: int = 5000,
) -> tuple[float, float, float]:
    """Difference of means (mean(a) - mean(b)) and unpaired 95% bootstrap CI."""
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    if not len(arr_a) or not len(arr_b):
        raise ValueError("unpaired inputs must be non-empty")
    rng = np.random.default_rng(seed)
    sa = rng.choice(arr_a, size=(draws, len(arr_a)), replace=True).mean(axis=1)
    sb = rng.choice(arr_b, size=(draws, len(arr_b)), replace=True).mean(axis=1)
    diff = sa - sb
    return float(arr_a.mean() - arr_b.mean()), float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))


def unpaired_permutation_test(
    a: np.ndarray,
    b: np.ndarray,
    seed: int = 0,
    draws: int = 10_000,
) -> float:
    """Two-sided unpaired label-shuffle permutation test for difference in means."""
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    na, nb = len(arr_a), len(arr_b)
    if not na or not nb:
        raise ValueError("unpaired inputs must be non-empty")
    combined = np.concatenate((arr_a, arr_b))
    observed = abs(float(arr_a.mean() - arr_b.mean()))
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(draws):
        perm = rng.permutation(combined)
        stat = abs(float(perm[:na].mean() - perm[na:].mean()))
        if stat >= observed - 1e-12:
            count += 1
    return float((count + 1) / (draws + 1))


def nonparametric_tost_equivalence(
    delta: np.ndarray,
    margin: float = 0.005,
    seed: int = 0,
    draws: int = 5000,
) -> dict[str, float | bool]:
    """Non-parametric equivalence test via 90% percentile bootstrap CI containment in [-margin, +margin]."""
    d = np.asarray(delta, dtype=float)
    if len(d) < 2:
        raise ValueError("nonparametric TOST requires at least 2 observations")
    rng = np.random.default_rng(seed)
    samples = rng.choice(d, size=(draws, len(d)), replace=True).mean(axis=1)
    lo = float(np.quantile(samples, 0.05))
    hi = float(np.quantile(samples, 0.95))
    return {
        "mean": float(d.mean()),
        "margin": float(margin),
        "boot_ci90_low": lo,
        "boot_ci90_high": hi,
        "equivalent": bool((lo > -margin) and (hi < margin)),
    }


def full_stream_queue_metrics(
    labels_full: np.ndarray,
    probs_full: np.ndarray,
    capacities: tuple[float, ...] = (0.01, 0.02, 0.05, 0.10),
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute assumption-free partial-identification bounds over all transactions (0=licit, 1=illicit, -1=unknown)."""
    y = np.asarray(labels_full, dtype=int)
    p = np.clip(np.asarray(probs_full, dtype=float), 0.0, 1.0)
    n_total = len(y)
    n_ill = int(np.sum(y == 1))
    n_lic = int(np.sum(y == 0))
    n_unk = int(np.sum(y == -1))

    result: dict[str, float] = {
        "n_total": float(n_total),
        "n_known_illicit": float(n_ill),
        "n_known_licit": float(n_lic),
        "n_unknown": float(n_unk),
        "unknown_pop_share": float(n_unk / n_total) if n_total else float("nan"),
    }

    order = np.argsort(-p, kind="mergesort")
    y_sorted = y[order]

    for rho in capacities:
        key = _capacity_key(rho)
        k = max(1, int(np.floor(rho * n_total))) if n_total > 0 else 0
        top = y_sorted[:k]
        k_ill = int(np.sum(top == 1))
        k_lic = int(np.sum(top == 0))
        k_unk = int(np.sum(top == -1))
        k_lab = k_ill + k_lic

        result[f"k_{key}"] = float(k)
        result[f"k_illicit_{key}"] = float(k_ill)
        result[f"k_licit_{key}"] = float(k_lic)
        result[f"k_unknown_{key}"] = float(k_unk)
        result[f"unknown_share_{key}"] = float(k_unk / k) if k else float("nan")
        result[f"licit_fp_rate_{key}"] = float(k_lic / k) if k else float("nan")
        # Sharp Manski bounds for full-stream Precision@K: [k_ill / K, (k_ill + k_unk) / K]
        result[f"prec_lb_{key}"] = float(k_ill / k) if k else float("nan")
        result[f"prec_ub_{key}"] = float((k_ill + k_unk) / k) if k else float("nan")
        result[f"prec_labeled_in_queue_{key}"] = float(k_ill / k_lab) if k_lab else float("nan")
        # Known-illicit recall & sharp unrestricted Manski bounds for true-illicit Recall@K
        result[f"known_recall_{key}"] = float(k_ill / n_ill) if n_ill else float("nan")
        denom_lb = n_ill + (n_unk - k_unk)
        denom_ub = n_ill + k_unk
        result[f"true_recall_lb_{key}"] = float(k_ill / denom_lb) if denom_lb else float("nan")
        result[f"true_recall_ub_{key}"] = float((k_ill + k_unk) / denom_ub) if denom_ub else float("nan")

    # Thresholded alerts (p >= threshold)
    alert_mask = p >= threshold
    n_alerts = int(np.sum(alert_mask))
    a_ill = int(np.sum(y[alert_mask] == 1))
    a_lic = int(np.sum(y[alert_mask] == 0))
    a_unk = int(np.sum(y[alert_mask] == -1))
    result["n_alerts_thr"] = float(n_alerts)
    result["n_illicit_thr"] = float(a_ill)
    result["n_licit_thr"] = float(a_lic)
    result["n_unknown_thr"] = float(a_unk)
    result["unknown_share_thr"] = float(a_unk / n_alerts) if n_alerts else float("nan")
    result["prec_lb_thr"] = float(a_ill / n_alerts) if n_alerts else float("nan")
    result["prec_ub_thr"] = float((a_ill + a_unk) / n_alerts) if n_alerts else float("nan")
    result["known_recall_thr"] = float(a_ill / n_ill) if n_ill else float("nan")
    return result


def per_timestep_full_stream_queue_metrics(
    timestamps_full: np.ndarray,
    labels_full: np.ndarray,
    probs_full: np.ndarray,
    capacities: tuple[float, ...] = (0.01, 0.02, 0.05, 0.10),
    threshold: float = 0.5,
) -> list[dict[str, float | int]]:
    """Compute sequential per-window full-stream partial-identification bounds per snapshot."""
    ts = np.asarray(timestamps_full, dtype=int)
    y = np.asarray(labels_full, dtype=int)
    p = np.asarray(probs_full, dtype=float)
    rows: list[dict[str, float | int]] = []
    for t in sorted(np.unique(ts)):
        mask = ts == t
        m = full_stream_queue_metrics(y[mask], p[mask], capacities=capacities, threshold=threshold)
        rows.append({"timestep": int(t), **m})
    return rows
