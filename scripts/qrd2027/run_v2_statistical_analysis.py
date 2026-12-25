"""QRD 2027 v2 Stage 5: Comprehensive Statistical Validation & Full-Stream Synthesis.

Implements all Phase 7 statistical hygiene requirements:
  - Separate labeled-only (N=16,670) and full-stream (N=67,504) summaries across all 10 seeds
  - Non-circular moving-block bootstrap (b=3) + retrospectively identified regime split (t=35..42 vs 43..49)
  - Strictly dependence-justified paired (same-model same-PRNG) vs. unpaired (cross-model-family) tests
  - Zero pseudo-replicated seed p-values for deterministic estimators (one-sample sign-flip vs constant)
  - Both parametric TOST (with Shapiro-Wilk diagnostic) and non-parametric 90% bootstrap equivalence
    across margin sensitivity grid eps in {0.005, 0.010, 0.020}
  - Explicit primary vs. exploratory hypothesis families with within-family BH-FDR multiplicity control
  - Exact parity check between preserved v1 (results/qrd2027/) and v2 (results/qrd2027_v2/) 3L GraphSAGE
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from atct.metrics import (
    bootstrap_mean_ci,
    calibration_curve_bins,
    noncircular_block_bootstrap_ci,
    nonparametric_tost_equivalence,
    paired_bootstrap_delta,
    paired_permutation_test,
    tost_equivalence,
    unpaired_bootstrap_delta,
    unpaired_permutation_test,
)

V2_DIR = Path("results/qrd2027_v2")
V1_DIR = Path("results/qrd2027")
DRAWS = 5000
MARGINS = (0.005, 0.010, 0.020)


def _paired_summary(
    a: np.ndarray,
    b: np.ndarray,
    primary_margin: float = 0.005,
    dependence_label: str = "paired_same_generator_seed",
) -> dict[str, object]:
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    delta = arr_a - arr_b
    n = len(delta)
    std_d = float(np.std(delta, ddof=1)) if n > 1 else 0.0
    det_a = bool(np.std(arr_a) < 1e-12)
    det_b = bool(np.std(arr_b) < 1e-12)
    is_det = bool(det_a and det_b)
    eff_dep = (
        "one_sample_random_context_draws"
        if (det_b and not det_a)
        else ("one_sample_stochastic_vs_deterministic_const" if (det_a and not det_b) else dependence_label)
    )

    margins_to_run = tuple(sorted(set(MARGINS) | {primary_margin}))
    if is_det:
        mean_d = float(delta.mean())
        return {
            "dependence": "deterministic_exact_diff",
            "n_effective": 1,
            "n_seeds_checked": n,
            "mean_a": float(arr_a.mean()),
            "mean_b": float(arr_b.mean()),
            "delta_mean": mean_d,
            "seed_bootstrap_95_ci": [mean_d, mean_d],
            "cohens_dz": None,
            "permutation_p": None,
            "wilcoxon_p": None,
            "shapiro_p": None,
            "equivalence_by_margin": {
                f"{m:.3f}": {
                    "parametric_tost_equivalent": bool(abs(mean_d) < m),
                    "nonparametric_boot90_equivalent": bool(abs(mean_d) < m),
                }
                for m in margins_to_run
            },
        }

    mean_d, lo, hi = paired_bootstrap_delta(arr_a, arr_b, seed=0, draws=DRAWS)
    p_perm = paired_permutation_test(arr_a, arr_b, seed=0)
    try:
        nonzero = delta[np.abs(delta) > 1e-12]
        p_wilcox = float(stats.wilcoxon(delta, zero_method="wilcox").pvalue) if len(nonzero) >= 1 else 1.0
    except ValueError:
        p_wilcox = float("nan")
    try:
        shapiro_p = float(stats.shapiro(delta).pvalue) if std_d > 1e-12 and n >= 3 else float("nan")
    except ValueError:
        shapiro_p = float("nan")
    cohens_dz = float(mean_d / std_d) if std_d > 1e-12 else float("nan")

    eq_grid = {}
    for m in margins_to_run:
        pt = tost_equivalence(delta, margin=m, alpha=0.05)
        nt = nonparametric_tost_equivalence(delta, margin=m, seed=0, draws=DRAWS)
        eq_grid[f"{m:.3f}"] = {
            "tost_p": pt["p_tost"],
            "parametric_tost_equivalent": pt["equivalent"],
            "tost_ci90": [pt["ci90_low"], pt["ci90_high"]],
            "boot_ci90": [nt["boot_ci90_low"], nt["boot_ci90_high"]],
            "nonparametric_boot90_equivalent": nt["equivalent"],
        }

    prim_key = f"{primary_margin:.3f}"
    return {
        "dependence": eff_dep,
        "n_pairs": n,
        "mean_a": float(arr_a.mean()),
        "mean_b": float(arr_b.mean()),
        "delta_mean": mean_d,
        "seed_bootstrap_95_ci": [lo, hi],
        "wins_a": int(np.sum(delta > 1e-12)),
        "losses_a": int(np.sum(delta < -1e-12)),
        "ties": int(np.sum(np.abs(delta) <= 1e-12)),
        "cohens_dz": cohens_dz,
        "permutation_p": p_perm,
        "wilcoxon_p": p_wilcox,
        "shapiro_p": shapiro_p,
        "primary_margin": primary_margin,
        "tost_p": eq_grid[prim_key]["tost_p"],
        "tost_equivalent": eq_grid[prim_key]["parametric_tost_equivalent"],
        "nonparametric_equivalent": eq_grid[prim_key]["nonparametric_boot90_equivalent"],
        "equivalence_by_margin": eq_grid,
    }


def _unpaired_summary(a: np.ndarray, b: np.ndarray) -> dict[str, object]:
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    det_a = bool(np.std(arr_a) < 1e-12)
    det_b = bool(np.std(arr_b) < 1e-12)
    diff = float(arr_a.mean() - arr_b.mean())
    if det_a and det_b:
        return {
            "dependence": "unpaired_deterministic_exact",
            "n_a_eff": 1,
            "n_b_eff": 1,
            "mean_a": float(arr_a.mean()),
            "mean_b": float(arr_b.mean()),
            "delta_mean": diff,
            "unpaired_bootstrap_95_ci": [diff, diff],
            "hedges_g": None,
            "unpaired_permutation_p": None,
            "mannwhitney_p": None,
        }
    if det_a != det_b:
        # One deterministic estimator (n_eff=1) vs one stochastic estimator (n=10):
        # avoid pseudo-replicating the deterministic constant; run exact one-sample sign-flip test.
        const_val = float(arr_a.mean()) if det_a else float(arr_b.mean())
        stoch = arr_b if det_a else arr_a
        signed_delta = (const_val - stoch) if det_a else (stoch - const_val)
        mean_d, lo, hi = bootstrap_mean_ci(signed_delta, seed=0, draws=DRAWS)
        p_one = paired_permutation_test(signed_delta, np.zeros_like(signed_delta), seed=0)
        sd_s = float(np.std(stoch, ddof=1)) if len(stoch) > 1 else 0.0
        one_sample_d = float(mean_d / sd_s) if sd_s > 1e-12 else float("nan")
        return {
            "dependence": "one_sample_stochastic_vs_deterministic_const",
            "n_a_eff": 1 if det_a else len(arr_a),
            "n_b_eff": 1 if det_b else len(arr_b),
            "mean_a": float(arr_a.mean()),
            "mean_b": float(arr_b.mean()),
            "delta_mean": mean_d,
            "unpaired_bootstrap_95_ci": [lo, hi],
            "hedges_g": one_sample_d,
            "unpaired_permutation_p": p_one,
            "mannwhitney_p": None,
        }
    mean_d, lo, hi = unpaired_bootstrap_delta(arr_a, arr_b, seed=0, draws=DRAWS)
    p_perm = unpaired_permutation_test(arr_a, arr_b, seed=0, draws=10_000)
    try:
        p_mw = float(stats.mannwhitneyu(arr_a, arr_b, alternative="two-sided").pvalue)
    except ValueError:
        p_mw = float("nan")
    na, nb = len(arr_a), len(arr_b)
    va = float(np.var(arr_a, ddof=1)) if na > 1 else 0.0
    vb = float(np.var(arr_b, ddof=1)) if nb > 1 else 0.0
    pooled_sd = float(np.sqrt(((na - 1) * va + (nb - 1) * vb) / max(na + nb - 2, 1)))
    j_corr = 1.0 - 3.0 / max(4 * (na + nb) - 9, 1)
    hedges_g = float((mean_d / pooled_sd) * j_corr) if pooled_sd > 1e-12 else float("nan")
    return {
        "dependence": "unpaired_cross_family_or_architecture",
        "n_a_eff": na,
        "n_b_eff": nb,
        "mean_a": float(arr_a.mean()),
        "mean_b": float(arr_b.mean()),
        "delta_mean": mean_d,
        "unpaired_bootstrap_95_ci": [lo, hi],
        "hedges_g": hedges_g,
        "unpaired_permutation_p": p_perm,
        "mannwhitney_p": p_mw,
    }


def _apply_family_bh_fdr(entries: list[tuple[dict, str]]) -> dict[str, object]:
    """Attach BH-FDR adjusted q-values across all testable (non-null p) tests in a primary family."""
    testable = [(d, key, float(d[key])) for d, key in entries if d.get(key) is not None and np.isfinite(d[key])]
    if not testable:
        return {"n_tests": 0, "n_rejected_q05": 0}
    raw_p = np.asarray([t[2] for t in testable], dtype=float)
    rej, qvals, _, _ = multipletests(raw_p, alpha=0.05, method="fdr_bh")
    for (d, _, _), q, r in zip(testable, qvals, rej):
        d["family_bh_q"] = float(q)
        d["family_bh_reject_05"] = bool(r)
    return {"n_tests": len(testable), "n_rejected_q05": int(np.sum(rej))}


def _regime_stats(ts_df: pd.DataFrame, col: str) -> dict[str, float]:
    pre = ts_df[ts_df["timestep"] <= 42][col].to_numpy(dtype=float)
    post = ts_df[ts_df["timestep"] >= 43][col].to_numpy(dtype=float)
    all_v = ts_df[col].to_numpy(dtype=float)
    nc_mean, nc_lo, nc_hi = noncircular_block_bootstrap_ci(all_v, block_size=3, seed=0, draws=DRAWS)
    return {
        "all_mean": nc_mean,
        "noncirc_mbb_ci_low": nc_lo,
        "noncirc_mbb_ci_high": nc_hi,
        "pre_mean": float(pre.mean()) if len(pre) else float("nan"),
        "pre_min": float(pre.min()) if len(pre) else float("nan"),
        "pre_max": float(pre.max()) if len(pre) else float("nan"),
        "post_mean": float(post.mean()) if len(post) else float("nan"),
        "post_min": float(post.min()) if len(post) else float("nan"),
        "post_max": float(post.max()) if len(post) else float("nan"),
    }


def main() -> None:
    tab_seed = pd.read_csv(V2_DIR / "tabular_per_seed.csv")
    tab_ts = pd.read_csv(V2_DIR / "tabular_per_timestep.csv")
    ctrl_seed = pd.read_csv(V2_DIR / "topology_controls_per_seed.csv")
    adapt_seed = pd.read_csv(V2_DIR / "adaptive_controls_per_seed.csv")
    adapt_ts = pd.read_csv(V2_DIR / "adaptive_controls_per_timestep.csv")
    fs_tab_seed = pd.read_csv(V2_DIR / "full_stream_tabular_per_seed.csv")
    fs_tab_ts = pd.read_csv(V2_DIR / "full_stream_tabular_per_timestep.csv")

    gs_seed = pd.read_csv(V2_DIR / "graphsage_v2_per_seed.csv")
    gs_ts = pd.read_csv(V2_DIR / "graphsage_v2_per_timestep.csv")
    fs_gs_seed = pd.read_csv(V2_DIR / "full_stream_graphsage_per_seed.csv")
    fs_gs_ts = pd.read_csv(V2_DIR / "full_stream_graphsage_per_timestep.csv")

    # Verify bit-for-bit numerical parity with preserved v1 3L bidirectional GraphSAGE
    v1_gs_seed = pd.read_csv(V1_DIR / "graphsage_per_seed.csv")
    v1_gs_ts = pd.read_csv(V1_DIR / "graphsage_per_timestep.csv")
    parity_checks = {}
    for fam in ("local", "full"):
        v1_sub = v1_gs_seed[(v1_gs_seed["feature_family"] == fam) & (v1_gs_seed["graph_regime"] == "none")].sort_values("seed")
        v2_sub = gs_seed[(gs_seed["model"] == "GraphSAGE_3L_bidirectional") & (gs_seed["feature_family"] == fam) & (gs_seed["graph_regime"] == "none")].sort_values("seed")
        if len(v1_sub) == len(v2_sub) and len(v1_sub) > 0:
            max_diff = float(np.max(np.abs(v1_sub["ap"].to_numpy() - v2_sub["ap"].to_numpy())))
            parity_checks[f"3L_bidirectional_{fam}_none_max_ap_diff_vs_v1"] = max_diff

    # Append preserved v1 3L edge_shuffle / degree_preserving / edge_removed (full) rows not re-run in v2
    v1_extra_mask = (
        ((v1_gs_seed["feature_family"] == "local") & (v1_gs_seed["graph_regime"].isin(["edge_shuffle", "degree_preserving"])))
        | ((v1_gs_seed["feature_family"] == "full") & (v1_gs_seed["graph_regime"].isin(["edge_shuffle", "degree_preserving", "edge_removed"])))
    )
    v1_extra = v1_gs_seed[v1_extra_mask].copy()
    v1_extra["model"] = "GraphSAGE_3L_bidirectional"
    v1_extra["num_layers"] = 3
    v1_extra["direction"] = "bidirectional"
    v1_extra["evaluation_regime"] = "static_chronological_v1_preserved"
    for col in ("recall_at_10pct", "precision_at_10pct"):
        if col not in v1_extra.columns:
            v1_extra[col] = np.nan
    v1_extra["n_params"] = v1_extra["feature_family"].map({"local": 111746, "full": 120962})

    v1_ts_extra_mask = (
        ((v1_gs_ts["feature_family"] == "local") & (v1_gs_ts["graph_regime"].isin(["edge_shuffle", "degree_preserving"])))
        | ((v1_gs_ts["feature_family"] == "full") & (v1_gs_ts["graph_regime"].isin(["edge_shuffle", "degree_preserving", "edge_removed"])))
    )
    v1_ts_extra = v1_gs_ts[v1_ts_extra_mask].copy()
    v1_ts_extra["model"] = "GraphSAGE_3L_bidirectional"
    v1_ts_extra["num_layers"] = 3
    v1_ts_extra["direction"] = "bidirectional"

    gs_all_seed = pd.concat([gs_seed, v1_extra], ignore_index=True, sort=False)
    gs_all_ts = pd.concat([gs_ts, v1_ts_extra], ignore_index=True, sort=False)

    # ------------------------------------------------------------------
    # 1. Master Labeled-Subset Results Table (master_results_v2.csv)
    # ------------------------------------------------------------------
    adapt_norm = adapt_seed.copy()
    adapt_norm["n_features"] = 165
    adapt_norm["control"] = adapt_norm["variant"] + "_d" + adapt_norm["label_delay"].astype(str)
    adapt_norm["graph_regime"] = "none"

    common_metrics = [
        "ap", "roc_auc", "brier", "ece", "f1", "precision", "recall", "pred_pos_rate",
        "recall_at_1pct", "precision_at_1pct", "recall_at_2pct", "precision_at_2pct",
        "recall_at_5pct", "precision_at_5pct", "recall_at_10pct", "precision_at_10pct",
    ]
    all_seed = pd.concat([
        tab_seed.assign(source="tabular_v2"),
        gs_all_seed.assign(source="graphsage_v2"),
        adapt_norm.assign(source="adaptive_v2"),
    ], ignore_index=True, sort=False)

    all_ts = pd.concat([
        tab_ts[["model", "feature_family", "control", "graph_regime", "seed", "timestep", "ap", "brier", "f1", "recall", "precision", "recall_at_5pct", "precision_at_5pct", "n_labeled", "n_illicit", "prevalence", "mean_prob", "pred_pos_rate"]],
        gs_all_ts[["model", "feature_family", "control", "graph_regime", "seed", "timestep", "ap", "brier", "f1", "recall", "precision", "recall_at_5pct", "precision_at_5pct", "n_labeled", "n_illicit", "prevalence", "mean_prob", "pred_pos_rate"]],
        adapt_ts.assign(
            feature_family="full",
            control=adapt_ts["variant"] + "_d" + adapt_ts["label_delay"].astype(str),
            graph_regime="none",
        )[["model", "feature_family", "control", "graph_regime", "seed", "timestep", "ap", "brier", "f1", "recall", "precision", "recall_at_5pct", "precision_at_5pct", "n_labeled", "n_illicit", "prevalence", "mean_prob", "pred_pos_rate"]],
    ], ignore_index=True, sort=False)

    master_rows = []
    group_cols = ["model", "feature_family", "n_features", "control", "graph_regime", "evaluation_regime"]
    for keys, grp in all_seed.groupby(group_cols, sort=False):
        model, fam, n_feat, ctrl, reg, eval_reg = keys
        ap_vals = grp["ap"].to_numpy(dtype=float)
        is_det = bool(np.std(ap_vals) < 1e-12)
        row: dict[str, object] = {
            "model": model,
            "feature_family": fam,
            "n_features": int(n_feat),
            "control": ctrl,
            "graph_regime": reg,
            "evaluation_regime": eval_reg,
            "n_seeds": int(len(grp)),
            "deterministic_across_seeds": is_det,
        }
        if "fit_sec" in grp.columns and grp["fit_sec"].notna().any():
            row["fit_sec_mean"] = float(grp["fit_sec"].mean())
        elif "elapsed_sec" in grp.columns and grp["elapsed_sec"].notna().any():
            row["fit_sec_mean"] = float(grp["elapsed_sec"].mean())
        if "n_params" in grp.columns and grp["n_params"].notna().any():
            row["complexity_mean"] = float(grp["n_params"].mean())
        elif "complexity_params_or_nodes" in grp.columns and grp["complexity_params_or_nodes"].notna().any():
            row["complexity_mean"] = float(grp["complexity_params_or_nodes"].mean())
        if "n_retrains" in grp.columns and grp["n_retrains"].notna().any():
            row["n_retrains_mean"] = float(grp["n_retrains"].mean())

        for metric in common_metrics:
            if metric in grp.columns and grp[metric].notna().any():
                vals = grp[metric].dropna().to_numpy(dtype=float)
                mean, lo, hi = bootstrap_mean_ci(vals, seed=0, draws=DRAWS)
                row[f"{metric}_mean"] = mean
                row[f"{metric}_seed_ci_low"] = lo
                row[f"{metric}_seed_ci_high"] = hi
        for extra in ("f1_val_threshold", "brier_platt", "ece_platt"):
            if extra in grp.columns and grp[extra].notna().any():
                row[f"{extra}_mean"] = float(grp[extra].mean())

        ts_sub = all_ts[
            (all_ts["model"] == model)
            & (all_ts["feature_family"] == fam)
            & (all_ts["control"] == ctrl)
            & (all_ts["graph_regime"] == reg)
        ]
        if len(ts_sub):
            ts_mean = ts_sub.groupby("timestep", as_index=False)[["ap", "recall_at_5pct", "brier", "f1"]].mean().sort_values("timestep")
            for tm in ("ap", "recall_at_5pct", "brier", "f1"):
                rs = _regime_stats(ts_mean, tm)
                row[f"ts_{tm}_mean"] = rs["all_mean"]
                row[f"ts_{tm}_ncmbb_lo"] = rs["noncirc_mbb_ci_low"]
                row[f"ts_{tm}_ncmbb_hi"] = rs["noncirc_mbb_ci_high"]
                row[f"ts_{tm}_pre35_42_mean"] = rs["pre_mean"]
                row[f"ts_{tm}_post43_49_mean"] = rs["post_mean"]
        master_rows.append(row)

    master_df = pd.DataFrame(master_rows)
    master_df.to_csv(V2_DIR / "master_results_v2.csv", index=False)

    # ------------------------------------------------------------------
    # 2. Full-Stream (N=67,504) Queue Bounds Summary (full_stream_summary_v2.csv)
    # ------------------------------------------------------------------
    fs_gs_norm = fs_gs_seed.copy()
    fs_gs_norm["control"] = fs_gs_norm["graph_regime"]
    fs_all_seed = pd.concat([fs_tab_seed, fs_gs_norm], ignore_index=True, sort=False)

    fs_gs_ts_norm = fs_gs_ts.copy()
    fs_gs_ts_norm["control"] = fs_gs_ts_norm["graph_regime"]
    fs_all_ts = pd.concat([fs_tab_ts, fs_gs_ts_norm], ignore_index=True, sort=False)

    fs_summary_rows = []
    fs_metrics = []
    for cap in ("1pct", "2pct", "5pct", "10pct"):
        fs_metrics.extend([
            f"k_illicit_{cap}", f"k_licit_{cap}", f"k_unknown_{cap}",
            f"unknown_share_{cap}", f"licit_fp_rate_{cap}",
            f"prec_lb_{cap}", f"prec_ub_{cap}", f"prec_labeled_in_queue_{cap}",
            f"known_recall_{cap}", f"true_recall_lb_{cap}", f"true_recall_ub_{cap}",
        ])
    fs_metrics.extend(["n_alerts_thr", "n_illicit_thr", "n_licit_thr", "n_unknown_thr", "unknown_share_thr", "prec_lb_thr", "prec_ub_thr", "known_recall_thr"])

    for (model, fam, ctrl, eval_reg), grp in fs_all_seed.groupby(["model", "feature_family", "control", "evaluation_regime"], sort=False):
        row = {
            "model": model,
            "feature_family": fam,
            "control": ctrl,
            "evaluation_regime": eval_reg,
            "n_seeds": int(len(grp)),
        }
        for col in fs_metrics:
            if col in grp.columns and grp[col].notna().any():
                vals = grp[col].dropna().to_numpy(dtype=float)
                m, lo, hi = bootstrap_mean_ci(vals, seed=0, draws=DRAWS)
                row[f"{col}_mean"] = m
                row[f"{col}_ci_lo"] = lo
                row[f"{col}_ci_hi"] = hi

        # Sequential per-window full-stream averages (overall, pre t=35..42, post t=43..49)
        ts_sub = fs_all_ts[
            (fs_all_ts["model"] == model)
            & (fs_all_ts["feature_family"] == fam)
            & (fs_all_ts["control"] == ctrl)
        ]
        if len(ts_sub):
            ts_m = ts_sub.groupby("timestep", as_index=False)[
                ["unknown_share_5pct", "prec_lb_5pct", "prec_ub_5pct", "known_recall_5pct", "unknown_share_10pct", "prec_lb_10pct", "prec_ub_10pct", "known_recall_10pct"]
            ].mean().sort_values("timestep")
            for col in ("unknown_share_5pct", "prec_lb_5pct", "prec_ub_5pct", "known_recall_5pct", "known_recall_10pct"):
                row[f"seq_{col}_all"] = float(ts_m[col].mean())
                row[f"seq_{col}_pre"] = float(ts_m[ts_m["timestep"] <= 42][col].mean())
                row[f"seq_{col}_post"] = float(ts_m[ts_m["timestep"] >= 43][col].mean())
        fs_summary_rows.append(row)

    fs_summary_df = pd.DataFrame(fs_summary_rows)
    fs_summary_df.to_csv(V2_DIR / "full_stream_summary_v2.csv", index=False)

    # ------------------------------------------------------------------
    # 3. Statistical Inference & Primary Family BH-FDR (statistical_tests_v2.json)
    # ------------------------------------------------------------------
    stats_out: dict[str, object] = {
        "v1_parity_checks": parity_checks,
        "primary_families_fdr_summary": {},
        "rq1_macro_context_controls": {},
        "rq2_feature_families_paired": {},
        "rq2_cross_family_unpaired": {},
        "rq2_graphsage_depth_and_direction": {},
        "rq2_graphsage_perturbations_paired": {},
        "rq3_adaptive_controls": {},
        "rq3_platt_calibration": {},
        "temporal_regime_diagnostics": {},
    }

    # Primary Family 1: Macro-context controls vs base (paired within same model & seed)
    fam1_tests: list[tuple[dict, str]] = []
    for model_name in ("LogisticRegression", "RandomForest", "HistGradientBoosting", "MLP"):
        m_df = ctrl_seed[ctrl_seed["model"] == model_name]
        piv_ap = m_df.pivot(index="seed", columns="control", values="ap")
        piv_r5 = m_df.pivot(index="seed", columns="control", values="recall_at_5pct")
        piv_br = m_df.pivot(index="seed", columns="control", values="brier")
        piv_f1 = m_df.pivot(index="seed", columns="control", values="f1")
        model_tests = {}
        for ctrl in (
            "base_plus_timestep",
            "base_plus_dag_invariants",
            "base_plus_dag_size_free",
            "base_plus_topo_unadj",
            "base_plus_topo_all55",
            "base_plus_random_context",
        ):
            dep_lbl = (
                "seed_indexed_independent_draws_sign_flip"
                if model_name in ("MLP", "RandomForest")
                else "paired_same_generator_seed"
            )
            ap_res = _paired_summary(
                piv_ap[ctrl].to_numpy(), piv_ap["base"].to_numpy(), primary_margin=0.005, dependence_label=dep_lbl
            )
            fam1_tests.append((ap_res, "permutation_p"))
            model_tests[f"{ctrl}_vs_base"] = {
                "ap": ap_res,
                "recall_at_5pct": _paired_summary(
                    piv_r5[ctrl].to_numpy(), piv_r5["base"].to_numpy(), primary_margin=0.005, dependence_label=dep_lbl
                ),
                "brier": _paired_summary(
                    piv_br[ctrl].to_numpy(), piv_br["base"].to_numpy(), primary_margin=0.002, dependence_label=dep_lbl
                ),
                "f1": _paired_summary(
                    piv_f1[ctrl].to_numpy(), piv_f1["base"].to_numpy(), primary_margin=0.005, dependence_label=dep_lbl
                ),
            }
        # Also compare DAG invariants vs timestep and random_context
        for ref in ("base_plus_timestep", "base_plus_random_context"):
            dep_lbl = (
                "seed_indexed_independent_draws_sign_flip"
                if model_name in ("MLP", "RandomForest")
                else "paired_same_generator_seed"
            )
            model_tests[f"dag_invariants_vs_{ref}"] = {
                "ap": _paired_summary(
                    piv_ap["base_plus_dag_invariants"].to_numpy(),
                    piv_ap[ref].to_numpy(),
                    primary_margin=0.005,
                    dependence_label=dep_lbl,
                ),
            }
        stats_out["rq1_macro_context_controls"][model_name] = model_tests
    stats_out["primary_families_fdr_summary"]["rq1_macro_context_ap"] = _apply_family_bh_fdr(fam1_tests)

    # Primary Family 2: Feature families (paired within model) + Cross-model (UNPAIRED!) + GraphSAGE depth/direction/perturbations
    fam2_tests: list[tuple[dict, str]] = []
    for model_name in ("LogisticRegression", "RandomForest", "HistGradientBoosting", "MLP"):
        m_df = tab_seed[tab_seed["model"] == model_name]
        piv_ap = m_df.pivot(index="seed", columns="feature_family", values="ap")
        piv_r5 = m_df.pivot(index="seed", columns="feature_family", values="recall_at_5pct")
        piv_f1 = m_df.pivot(index="seed", columns="feature_family", values="f1")
        dep_ff = (
            "seed_indexed_independent_draws_sign_flip"
            if model_name in ("MLP", "RandomForest")
            else "paired_same_generator_seed"
        )
        ap_fl = _paired_summary(piv_ap["full"].to_numpy(), piv_ap["local"].to_numpy(), dependence_label=dep_ff)
        fam2_tests.append((ap_fl, "permutation_p"))
        stats_out["rq2_feature_families_paired"][model_name] = {
            "full_vs_local": {
                "ap": ap_fl,
                "recall_at_5pct": _paired_summary(piv_r5["full"].to_numpy(), piv_r5["local"].to_numpy(), dependence_label=dep_ff),
                "f1": _paired_summary(piv_f1["full"].to_numpy(), piv_f1["local"].to_numpy(), dependence_label=dep_ff),
            },
            "agg_vs_local": {
                "ap": _paired_summary(piv_ap["agg"].to_numpy(), piv_ap["local"].to_numpy(), dependence_label=dep_ff),
                "f1": _paired_summary(piv_f1["agg"].to_numpy(), piv_f1["local"].to_numpy(), dependence_label=dep_ff),
            },
        }

    # Strictly UNPAIRED cross-family comparisons (different libraries/PRNGs)
    rf_loc = tab_seed[(tab_seed["model"] == "RandomForest") & (tab_seed["feature_family"] == "local")]
    rf_full = tab_seed[(tab_seed["model"] == "RandomForest") & (tab_seed["feature_family"] == "full")]
    hgb_loc = tab_seed[(tab_seed["model"] == "HistGradientBoosting") & (tab_seed["feature_family"] == "local")]
    hgb_full = tab_seed[(tab_seed["model"] == "HistGradientBoosting") & (tab_seed["feature_family"] == "full")]
    mlp_full = tab_seed[(tab_seed["model"] == "MLP") & (tab_seed["feature_family"] == "full")]
    gs3_loc = gs_seed[(gs_seed["model"] == "GraphSAGE_3L_bidirectional") & (gs_seed["feature_family"] == "local") & (gs_seed["graph_regime"] == "none")]
    gs2_loc = gs_seed[(gs_seed["model"] == "GraphSAGE_2L_bidirectional") & (gs_seed["feature_family"] == "local") & (gs_seed["graph_regime"] == "none")]
    gs2_dual = gs_seed[(gs_seed["model"] == "GraphSAGE_2L_directed_dual") & (gs_seed["feature_family"] == "local") & (gs_seed["graph_regime"] == "none")]
    gs1_loc = gs_seed[(gs_seed["model"] == "GraphSAGE_1L_bidirectional") & (gs_seed["feature_family"] == "local") & (gs_seed["graph_regime"] == "none")]

    cross_pairs = [
        ("GraphSAGE_3L_bidir_local_vs_RF_local", gs3_loc, rf_loc),
        ("GraphSAGE_2L_bidir_local_vs_RF_local", gs2_loc, rf_loc),
        ("GraphSAGE_2L_directed_dual_local_vs_RF_local", gs2_dual, rf_loc),
        ("GraphSAGE_1L_bidir_local_vs_RF_local", gs1_loc, rf_loc),
        ("GraphSAGE_1L_bidir_local_vs_HGB_local", gs1_loc, hgb_loc),
        ("HGB_full_vs_RF_full", hgb_full, rf_full),
        ("HGB_local_vs_RF_local", hgb_loc, rf_loc),
        ("MLP_full_vs_RF_full", mlp_full, rf_full),
    ]
    for cname, df_a, df_b in cross_pairs:
        if len(df_a) and len(df_b):
            res_ap = _unpaired_summary(df_a["ap"].to_numpy(), df_b["ap"].to_numpy())
            fam2_tests.append((res_ap, "unpaired_permutation_p"))
            stats_out["rq2_cross_family_unpaired"][cname] = {
                "ap": res_ap,
                "recall_at_5pct": _unpaired_summary(df_a["recall_at_5pct"].to_numpy(), df_b["recall_at_5pct"].to_numpy()),
                "brier": _unpaired_summary(df_a["brier"].to_numpy(), df_b["brier"].to_numpy()),
                "f1": _unpaired_summary(df_a["f1"].to_numpy(), df_b["f1"].to_numpy()),
            }

    # GraphSAGE within-architecture perturbations (paired by exact PyTorch seed)
    for (model_id, fam), sub in gs_all_seed.groupby(["model", "feature_family"]):
        piv_ap = sub.pivot(index="seed", columns="graph_regime", values="ap")
        piv_r5 = sub.pivot(index="seed", columns="graph_regime", values="recall_at_5pct")
        piv_br = sub.pivot(index="seed", columns="graph_regime", values="brier")
        piv_f1 = sub.pivot(index="seed", columns="graph_regime", values="f1")
        if "none" not in piv_ap.columns:
            continue
        m_tests = {}
        for pert in ("edge_removed", "degree_preserving", "edge_shuffle"):
            if pert in piv_ap.columns:
                valid = piv_ap[["none", pert]].dropna().index
                if len(valid):
                    ap_p = _paired_summary(piv_ap.loc[valid, pert].to_numpy(), piv_ap.loc[valid, "none"].to_numpy())
                    fam2_tests.append((ap_p, "permutation_p"))
                    m_tests[f"{pert}_vs_real"] = {
                        "ap": ap_p,
                        "recall_at_5pct": _paired_summary(piv_r5.loc[valid, pert].to_numpy(), piv_r5.loc[valid, "none"].to_numpy()),
                        "brier": _paired_summary(piv_br.loc[valid, pert].to_numpy(), piv_br.loc[valid, "none"].to_numpy()),
                        "f1": _paired_summary(piv_f1.loc[valid, pert].to_numpy(), piv_f1.loc[valid, "none"].to_numpy()),
                    }
        if m_tests:
            stats_out["rq2_graphsage_perturbations_paired"][f"{model_id}__{fam}"] = m_tests

    # Depth & direction comparisons (UNPAIRED across distinct GNN parameterizations!)
    gs_arch_pairs = [
        ("1L_bidir_vs_3L_bidir_local_real", "GraphSAGE_1L_bidirectional", "GraphSAGE_3L_bidirectional"),
        ("2L_bidir_vs_3L_bidir_local_real", "GraphSAGE_2L_bidirectional", "GraphSAGE_3L_bidirectional"),
        ("2L_backward_vs_2L_bidir_local_real", "GraphSAGE_2L_backward", "GraphSAGE_2L_bidirectional"),
        ("2L_forward_vs_2L_bidir_local_real", "GraphSAGE_2L_forward", "GraphSAGE_2L_bidirectional"),
        ("2L_directed_dual_vs_2L_bidir_local_real", "GraphSAGE_2L_directed_dual", "GraphSAGE_2L_bidirectional"),
        ("2L_backward_vs_2L_forward_local_real", "GraphSAGE_2L_backward", "GraphSAGE_2L_forward"),
        ("3L_backward_vs_3L_bidir_local_real", "GraphSAGE_3L_backward", "GraphSAGE_3L_bidirectional"),
        ("3L_directed_dual_vs_3L_bidir_local_real", "GraphSAGE_3L_directed_dual", "GraphSAGE_3L_bidirectional"),
    ]
    for label, ma, mb in gs_arch_pairs:
        da = gs_seed[(gs_seed["model"] == ma) & (gs_seed["feature_family"] == "local") & (gs_seed["graph_regime"] == "none")]
        db = gs_seed[(gs_seed["model"] == mb) & (gs_seed["feature_family"] == "local") & (gs_seed["graph_regime"] == "none")]
        if len(da) and len(db):
            res_ap = _unpaired_summary(da["ap"].to_numpy(), db["ap"].to_numpy())
            fam2_tests.append((res_ap, "unpaired_permutation_p"))
            stats_out["rq2_graphsage_depth_and_direction"][label] = {
                "ap": res_ap,
                "recall_at_5pct": _unpaired_summary(da["recall_at_5pct"].to_numpy(), db["recall_at_5pct"].to_numpy()),
                "brier": _unpaired_summary(da["brier"].to_numpy(), db["brier"].to_numpy()),
                "f1": _unpaired_summary(da["f1"].to_numpy(), db["f1"].to_numpy()),
            }
    stats_out["primary_families_fdr_summary"]["rq2_relational_and_architecture_ap"] = _apply_family_bh_fdr(fam2_tests)

    # Primary Family 3: Adaptive RF controls vs Static RF & vs SlidingWindowRF + Platt calibration
    fam3_tests: list[tuple[dict, str]] = []
    rf_full_idx = rf_full.set_index("seed")
    for (variant, delay), sub in adapt_seed.groupby(["variant", "label_delay"]):
        sub_i = sub.set_index("seed")
        common = sorted(set(rf_full_idx.index) & set(sub_i.index))
        ap_vs_stat = _paired_summary(sub_i.loc[common, "ap"].to_numpy(), rf_full_idx.loc[common, "ap"].to_numpy())
        fam3_tests.append((ap_vs_stat, "permutation_p"))
        stats_out["rq3_adaptive_controls"][f"{variant}_d{delay}_vs_StaticRF"] = {
            "n_retrains_mean": float(sub["n_retrains"].mean()),
            "ap": ap_vs_stat,
            "recall_at_5pct": _paired_summary(sub_i.loc[common, "recall_at_5pct"].to_numpy(), rf_full_idx.loc[common, "recall_at_5pct"].to_numpy()),
            "brier": _paired_summary(sub_i.loc[common, "brier"].to_numpy(), rf_full_idx.loc[common, "brier"].to_numpy(), primary_margin=0.002),
            "f1": _paired_summary(sub_i.loc[common, "f1"].to_numpy(), rf_full_idx.loc[common, "f1"].to_numpy()),
            "f1_val_threshold": _paired_summary(sub_i.loc[common, "f1_val_threshold"].to_numpy(), rf_full_idx.loc[common, "f1_val_threshold"].to_numpy()),
        }

    # Direct paired comparison: WarmStartDDMRF vs SlidingWindowRF and ExpandingWindowRF vs SlidingWindowRF
    for delay in (1, 2, 4):
        sw = adapt_seed[(adapt_seed["variant"] == "SlidingWindowRF") & (adapt_seed["label_delay"] == delay)].set_index("seed")
        for other_v in ("ExpandingWindowRF", "DDM_WarmStart_RF"):
            ot = adapt_seed[(adapt_seed["variant"] == other_v) & (adapt_seed["label_delay"] == delay)].set_index("seed")
            common = sorted(set(sw.index) & set(ot.index))
            if common:
                ap_cmp = _paired_summary(ot.loc[common, "ap"].to_numpy(), sw.loc[common, "ap"].to_numpy())
                fam3_tests.append((ap_cmp, "permutation_p"))
                stats_out["rq3_adaptive_controls"][f"{other_v}_vs_SlidingWindowRF_d{delay}"] = {
                    "ap": ap_cmp,
                    "brier": _paired_summary(ot.loc[common, "brier"].to_numpy(), sw.loc[common, "brier"].to_numpy(), primary_margin=0.002),
                    "f1": _paired_summary(ot.loc[common, "f1"].to_numpy(), sw.loc[common, "f1"].to_numpy()),
                }

    # Feature-family-specific Platt calibration vs Raw (all 4 tabular models x 3 feature families)
    for fam in ("local", "agg", "full"):
        fam_cal = {}
        for model_name in ("LogisticRegression", "RandomForest", "HistGradientBoosting", "MLP"):
            sub = tab_seed[(tab_seed["model"] == model_name) & (tab_seed["feature_family"] == fam)].sort_values("seed")
            br_c = _paired_summary(sub["brier_platt"].to_numpy(), sub["brier"].to_numpy(), primary_margin=0.002)
            fam3_tests.append((br_c, "permutation_p"))
            fam_cal[model_name] = {
                "brier_platt_vs_raw": br_c,
                "ece_platt_vs_raw": _paired_summary(sub["ece_platt"].to_numpy(), sub["ece"].to_numpy(), primary_margin=0.005),
            }
        stats_out["rq3_platt_calibration"][fam] = fam_cal
    stats_out["primary_families_fdr_summary"]["rq3_adaptive_and_calibration"] = _apply_family_bh_fdr(fam3_tests)

    # ------------------------------------------------------------------
    # 4. Per-Timestep Diagnostics (t=35..49) & Regime Split
    # ------------------------------------------------------------------
    primary_ts_specs = [
        ("LogisticRegression", "full", "base", "none", "LR_full"),
        ("RandomForest", "local", "base", "none", "RF_local"),
        ("RandomForest", "full", "base", "none", "RF_full"),
        ("HistGradientBoosting", "local", "base", "none", "HGB_local"),
        ("HistGradientBoosting", "full", "base", "none", "HGB_full"),
        ("MLP", "full", "base", "none", "MLP_full"),
        ("GraphSAGE_2L_directed_dual", "local", "base", "none", "GS_2L_dual_local"),
        ("GraphSAGE_3L_bidirectional", "local", "base", "none", "GS_3L_bidir_local"),
        ("GraphSAGE_3L_bidirectional", "full", "base", "none", "GS_3L_bidir_full"),
        ("SlidingWindowRF_d1", "full", "SlidingWindowRF_d1", "none", "SlidingRF_d1"),
        ("ExpandingWindowRF_d1", "full", "ExpandingWindowRF_d1", "none", "ExpandingRF_d1"),
        ("DDM_WarmStart_RF_d1", "full", "DDM_WarmStart_RF_d1", "none", "WarmDDMRF_d1"),
    ]
    ts_parts = []
    for model, fam, ctrl, reg, label in primary_ts_specs:
        sub = all_ts[
            (all_ts["model"] == model)
            & (all_ts["feature_family"] == fam)
            & (all_ts["control"] == ctrl)
            & (all_ts["graph_regime"] == reg)
        ]
        if not len(sub):
            continue
        agg = sub.groupby("timestep", as_index=False).agg(
            n_labeled=("n_labeled", "first"),
            n_illicit=("n_illicit", "first"),
            prevalence=("prevalence", "first"),
            ap=("ap", "mean"),
            brier=("brier", "mean"),
            recall=("recall", "mean"),
            precision=("precision", "mean"),
            f1=("f1", "mean"),
            recall_at_5pct=("recall_at_5pct", "mean"),
            precision_at_5pct=("precision_at_5pct", "mean"),
            mean_prob=("mean_prob", "mean"),
            pred_pos_rate=("pred_pos_rate", "mean"),
        )
        agg.insert(0, "config", label)
        ts_parts.append(agg)

    ts_diag_df = pd.concat(ts_parts, ignore_index=True)
    ts_diag_df.to_csv(V2_DIR / "per_timestep_diagnostics_v2.csv", index=False)

    # Regime summary diagnostics across primary configs
    reg_diag = {}
    for cfg, grp in ts_diag_df.groupby("config"):
        reg_diag[str(cfg)] = {
            "ap": _regime_stats(grp, "ap"),
            "recall_at_5pct": _regime_stats(grp, "recall_at_5pct"),
            "f1": _regime_stats(grp, "f1"),
            "brier": _regime_stats(grp, "brier"),
        }
    stats_out["temporal_regime_diagnostics"] = reg_diag

    # ------------------------------------------------------------------
    # 5. Calibration Reliability Bins (calibration_bins_v2.csv)
    # ------------------------------------------------------------------
    tab_probs = np.load(V2_DIR / "tabular_mean_probs.npz")
    y_test = tab_probs["labels"]
    cal_rows = []
    for key, label in (
        ("LogisticRegression__full__base", "LR (Full)"),
        ("RandomForest__full__base", "RF (Full)"),
        ("HistGradientBoosting__full__base", "HistGBDT (Full)"),
        ("MLP__full__base", "MLP (Full)"),
    ):
        for b in calibration_curve_bins(y_test, tab_probs[key], n_bins=10):
            cal_rows.append({"model_label": label, **b})

    probs_dir = V2_DIR / "graphsage_probs"
    for pat, label in (
        ("local__3L_bidirectional__none__seed*.npy", "GraphSAGE 3L Bidir (Local)"),
        ("local__2L_directed_dual__none__seed*.npy", "GraphSAGE 2L Dual (Local)"),
        ("full__3L_bidirectional__none__seed*.npy", "GraphSAGE 3L Bidir (Full)"),
    ):
        files = sorted(probs_dir.glob(pat))
        if files:
            mean_p = np.mean([np.load(f) for f in files], axis=0)
            for b in calibration_curve_bins(y_test, mean_p, n_bins=10):
                cal_rows.append({"model_label": label, **b})

    pd.DataFrame(cal_rows).to_csv(V2_DIR / "calibration_bins_v2.csv", index=False)
    (V2_DIR / "statistical_tests_v2.json").write_text(json.dumps(stats_out, indent=2) + "\n")

    print("v2 Statistical synthesis complete.")
    print("v1 Parity checks:", parity_checks)
    print(master_df[["model", "feature_family", "graph_regime", "ap_mean", "recall_at_5pct_mean", "brier_mean", "f1_mean"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
