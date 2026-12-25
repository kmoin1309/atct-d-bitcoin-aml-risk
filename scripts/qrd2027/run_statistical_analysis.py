"""QRD 2027 Stage 5: Comprehensive Statistical Audit & Effect-Size Synthesis.

Reads Stage 1-4 outputs from results/qrd2027/ and computes:
  - master_results.csv: complete benchmark matrix (AP, ROC-AUC, Recall@1/2/5%,
    Precision@1/2/5%, Brier, ECE, Precision, Recall, F1, pred_pos_rate) with
    algorithmic seed 95% bootstrap CIs AND temporal moving-block bootstrap 95% CIs
  - statistical_tests.json: paired deltas, exact paired permutation p-values,
    Wilcoxon signed-rank p-values, seed bootstrap 95% CIs, and TOST equivalence
    tests (margin=0.005) for:
      * RQ-A: Topology / macro-context controls vs base (and vs timestep & random)
      * RQ-B: Local vs Agg vs Full across LR, RF, MLP, GraphSAGE; GraphSAGE real vs
              destination-permuted vs degree-preserving vs edge-removed (both local & full)
      * RQ-C: Operational Recall@K / Precision@K comparisons
      * RQ-D: Calibration (raw vs Platt) and temporal zero-recall window comparisons
  - per_timestep_diagnostics.csv: t=35..49 window-level table across primary models
  - calibration_bins.csv: 10-bin reliability diagram data for primary models
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from atct.metrics import (
    bootstrap_mean_ci,
    calibration_curve_bins,
    moving_block_bootstrap_ci,
    paired_bootstrap_delta,
    paired_permutation_test,
    tost_equivalence,
)

OUTPUT_DIR = Path("results/qrd2027")
DRAWS = 5000


def _paired_summary(a: np.ndarray, b: np.ndarray, margin: float = 0.005) -> dict[str, object]:
    delta = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    mean, lo, hi = paired_bootstrap_delta(a, b, seed=0, draws=DRAWS)
    p_perm = paired_permutation_test(a, b, seed=0)
    try:
        nonzero = delta[np.abs(delta) > 1e-12]
        if len(nonzero) >= 1:
            w_stat, p_wilcox = stats.wilcoxon(delta, zero_method="wilcox")
            p_wilcox = float(p_wilcox)
            w_stat = float(w_stat)
        else:
            w_stat, p_wilcox = 0.0, 1.0
    except ValueError:
        w_stat, p_wilcox = float("nan"), float("nan")
    tost = tost_equivalence(delta, margin=margin, alpha=0.05)
    return {
        "n_pairs": int(len(delta)),
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "delta_mean": mean,
        "seed_bootstrap_95_ci": [lo, hi],
        "wins_a": int(np.sum(delta > 1e-12)),
        "losses_a": int(np.sum(delta < -1e-12)),
        "ties": int(np.sum(np.abs(delta) <= 1e-12)),
        "permutation_p": p_perm,
        "wilcoxon_stat": w_stat,
        "wilcoxon_p": p_wilcox,
        "tost_margin": margin,
        "tost_p": tost["p_tost"],
        "tost_equivalent": tost["equivalent"],
        "tost_ci90": [tost["ci90_low"], tost["ci90_high"]],
    }


def main() -> None:
    tab_seed = pd.read_csv(OUTPUT_DIR / "tabular_per_seed.csv")
    tab_ts = pd.read_csv(OUTPUT_DIR / "tabular_per_timestep.csv")
    ctrl_seed = pd.read_csv(OUTPUT_DIR / "topology_controls_per_seed.csv")
    ddm_seed = pd.read_csv(OUTPUT_DIR / "ddm_prequential_per_seed.csv")
    ddm_ts = pd.read_csv(OUTPUT_DIR / "ddm_prequential_per_timestep.csv")
    gs_seed = pd.read_csv(OUTPUT_DIR / "graphsage_per_seed.csv")
    gs_ts = pd.read_csv(OUTPUT_DIR / "graphsage_per_timestep.csv")

    # ------------------------------------------------------------------
    # 1. Master Results Table (seed bootstrap + temporal block bootstrap)
    # ------------------------------------------------------------------
    common_cols = [
        "model", "feature_family", "n_features", "control", "graph_regime",
        "evaluation_regime", "seed", "ap", "roc_auc", "brier", "ece",
        "f1", "precision", "recall", "pred_pos_rate", "mean_prob",
        "recall_at_1pct", "precision_at_1pct", "recall_at_2pct",
        "precision_at_2pct", "recall_at_5pct", "precision_at_5pct",
    ]
    ddm_norm = ddm_seed.copy()
    ddm_norm["n_features"] = 165
    ddm_norm["control"] = "prequential_ddm"
    ddm_norm["graph_regime"] = "none"

    all_seed = pd.concat(
        [tab_seed[common_cols], gs_seed[common_cols], ddm_norm[common_cols]],
        ignore_index=True,
    )

    all_ts = pd.concat(
        [
            tab_ts[["model", "feature_family", "control", "graph_regime", "seed", "timestep", "ap", "brier", "f1", "recall", "precision", "recall_at_5pct", "precision_at_5pct", "n_labeled", "n_illicit", "prevalence", "mean_prob", "pred_pos_rate"]],
            gs_ts[["model", "feature_family", "control", "graph_regime", "seed", "timestep", "ap", "brier", "f1", "recall", "precision", "recall_at_5pct", "precision_at_5pct", "n_labeled", "n_illicit", "prevalence", "mean_prob", "pred_pos_rate"]],
            ddm_ts.assign(feature_family="full", control="prequential_ddm", graph_regime="none")[["model", "feature_family", "control", "graph_regime", "seed", "timestep", "ap", "brier", "f1", "recall", "precision", "recall_at_5pct", "precision_at_5pct", "n_labeled", "n_illicit", "prevalence", "mean_prob", "pred_pos_rate"]],
        ],
        ignore_index=True,
    )

    master_rows = []
    group_cols = ["model", "feature_family", "n_features", "control", "graph_regime", "evaluation_regime"]
    for keys, grp in all_seed.groupby(group_cols, sort=False):
        model, fam, n_feat, ctrl, reg, eval_reg = keys
        row: dict[str, object] = {
            "model": model,
            "feature_family": fam,
            "n_features": int(n_feat),
            "control": ctrl,
            "graph_regime": reg,
            "evaluation_regime": eval_reg,
            "n_seeds": int(len(grp)),
        }
        for metric in (
            "ap", "roc_auc", "brier", "ece", "f1", "precision", "recall",
            "pred_pos_rate", "recall_at_1pct", "precision_at_1pct",
            "recall_at_2pct", "precision_at_2pct", "recall_at_5pct", "precision_at_5pct",
        ):
            mean, lo, hi = bootstrap_mean_ci(grp[metric].to_numpy(dtype=float), seed=0, draws=DRAWS)
            row[f"{metric}_mean"] = mean
            row[f"{metric}_seed_ci_low"] = lo
            row[f"{metric}_seed_ci_high"] = hi

        # Temporal moving-block bootstrap CI on per-timestep seed-averaged AP & Recall@5%
        ts_sub = all_ts[
            (all_ts["model"] == model)
            & (all_ts["feature_family"] == fam)
            & (all_ts["control"] == ctrl)
            & (all_ts["graph_regime"] == reg)
        ]
        if len(ts_sub):
            ts_mean = ts_sub.groupby("timestep", as_index=False)[["ap", "recall_at_5pct", "brier", "f1"]].mean().sort_values("timestep")
            for tm in ("ap", "recall_at_5pct", "brier", "f1"):
                t_mean, t_lo, t_hi = moving_block_bootstrap_ci(ts_mean[tm].to_numpy(dtype=float), block_size=3, seed=0, draws=DRAWS)
                row[f"timestep_{tm}_mean"] = t_mean
                row[f"timestep_{tm}_block_ci_low"] = t_lo
                row[f"timestep_{tm}_block_ci_high"] = t_hi
        master_rows.append(row)

    master_df = pd.DataFrame(master_rows)
    master_df.to_csv(OUTPUT_DIR / "master_results.csv", index=False)

    # ------------------------------------------------------------------
    # 2. Paired Hypothesis Tests & Effect Sizes (RQ-A, RQ-B, RQ-C, RQ-D)
    # ------------------------------------------------------------------
    stats_out: dict[str, object] = {
        "rq_a_topology_controls": {},
        "rq_b_feature_families": {},
        "rq_b_graph_perturbations": {},
        "rq_d_platt_calibration": {},
        "secondary_ddm_vs_static_rf": {},
        "temporal_failure_diagnostics": {},
    }

    # RQ-A: topology & macro-context controls vs base (and topo vs timestep)
    for model_name in ("LogisticRegression", "RandomForest", "MLP"):
        m_df = ctrl_seed[ctrl_seed["model"] == model_name]
        piv_ap = m_df.pivot(index="seed", columns="control", values="ap")
        piv_r5 = m_df.pivot(index="seed", columns="control", values="recall_at_5pct")
        piv_br = m_df.pivot(index="seed", columns="control", values="brier")
        piv_f1 = m_df.pivot(index="seed", columns="control", values="f1")
        model_tests = {}
        for ctrl in ("base_plus_timestep", "base_plus_topo_unadj", "base_plus_topo_all55", "base_plus_random_context"):
            model_tests[f"{ctrl}_vs_base"] = {
                "ap": _paired_summary(piv_ap[ctrl].to_numpy(), piv_ap["base"].to_numpy(), margin=0.005),
                "recall_at_5pct": _paired_summary(piv_r5[ctrl].to_numpy(), piv_r5["base"].to_numpy(), margin=0.005),
                "brier": _paired_summary(piv_br[ctrl].to_numpy(), piv_br["base"].to_numpy(), margin=0.002),
                "f1": _paired_summary(piv_f1[ctrl].to_numpy(), piv_f1["base"].to_numpy(), margin=0.005),
            }
        # Direct contrast: topo_unadj vs timestep and topo_all55 vs timestep
        for ctrl in ("base_plus_topo_unadj", "base_plus_topo_all55"):
            model_tests[f"{ctrl}_vs_timestep"] = {
                "ap": _paired_summary(piv_ap[ctrl].to_numpy(), piv_ap["base_plus_timestep"].to_numpy(), margin=0.005),
                "f1": _paired_summary(piv_f1[ctrl].to_numpy(), piv_f1["base_plus_timestep"].to_numpy(), margin=0.005),
            }
        stats_out["rq_a_topology_controls"][model_name] = model_tests

    # RQ-B part 1: Feature families (full vs local, agg vs local) for LR, RF, MLP, GraphSAGE(none)
    for model_name in ("LogisticRegression", "RandomForest", "MLP"):
        m_df = tab_seed[tab_seed["model"] == model_name]
        piv_ap = m_df.pivot(index="seed", columns="feature_family", values="ap")
        piv_r5 = m_df.pivot(index="seed", columns="feature_family", values="recall_at_5pct")
        piv_f1 = m_df.pivot(index="seed", columns="feature_family", values="f1")
        stats_out["rq_b_feature_families"][model_name] = {
            "full_vs_local": {
                "ap": _paired_summary(piv_ap["full"].to_numpy(), piv_ap["local"].to_numpy()),
                "recall_at_5pct": _paired_summary(piv_r5["full"].to_numpy(), piv_r5["local"].to_numpy()),
                "f1": _paired_summary(piv_f1["full"].to_numpy(), piv_f1["local"].to_numpy()),
            },
            "agg_vs_local": {
                "ap": _paired_summary(piv_ap["agg"].to_numpy(), piv_ap["local"].to_numpy()),
                "f1": _paired_summary(piv_f1["agg"].to_numpy(), piv_f1["local"].to_numpy()),
            },
        }

    # GraphSAGE local vs RF local (fair no-preaggregated-neighborhood comparison!)
    rf_loc = tab_seed[(tab_seed["model"] == "RandomForest") & (tab_seed["feature_family"] == "local")].set_index("seed")
    gs_loc_real = gs_seed[(gs_seed["feature_family"] == "local") & (gs_seed["graph_regime"] == "none")].set_index("seed")
    common_seeds = sorted(set(rf_loc.index) & set(gs_loc_real.index))
    stats_out["rq_b_feature_families"]["GraphSAGE_local_vs_RF_local"] = {
        "ap": _paired_summary(gs_loc_real.loc[common_seeds, "ap"].to_numpy(), rf_loc.loc[common_seeds, "ap"].to_numpy()),
        "recall_at_5pct": _paired_summary(gs_loc_real.loc[common_seeds, "recall_at_5pct"].to_numpy(), rf_loc.loc[common_seeds, "recall_at_5pct"].to_numpy()),
        "brier": _paired_summary(gs_loc_real.loc[common_seeds, "brier"].to_numpy(), rf_loc.loc[common_seeds, "brier"].to_numpy()),
        "f1": _paired_summary(gs_loc_real.loc[common_seeds, "f1"].to_numpy(), rf_loc.loc[common_seeds, "f1"].to_numpy()),
    }

    # RQ-B part 2: GraphSAGE perturbations (real vs edge_shuffle, degree_preserving, edge_removed)
    for fam in ("local", "full"):
        sub = gs_seed[gs_seed["feature_family"] == fam]
        piv_ap = sub.pivot(index="seed", columns="graph_regime", values="ap")
        piv_r5 = sub.pivot(index="seed", columns="graph_regime", values="recall_at_5pct")
        piv_br = sub.pivot(index="seed", columns="graph_regime", values="brier")
        piv_f1 = sub.pivot(index="seed", columns="graph_regime", values="f1")
        fam_tests = {}
        for pert in ("edge_shuffle", "degree_preserving", "edge_removed"):
            if pert in piv_ap.columns and "none" in piv_ap.columns:
                valid = piv_ap[["none", pert]].dropna().index
                fam_tests[f"{pert}_vs_real"] = {
                    "ap": _paired_summary(piv_ap.loc[valid, pert].to_numpy(), piv_ap.loc[valid, "none"].to_numpy()),
                    "recall_at_5pct": _paired_summary(piv_r5.loc[valid, pert].to_numpy(), piv_r5.loc[valid, "none"].to_numpy()),
                    "brier": _paired_summary(piv_br.loc[valid, pert].to_numpy(), piv_br.loc[valid, "none"].to_numpy()),
                    "f1": _paired_summary(piv_f1.loc[valid, pert].to_numpy(), piv_f1.loc[valid, "none"].to_numpy()),
                }
        stats_out["rq_b_graph_perturbations"][fam] = fam_tests

    # RQ-D: Raw vs Platt calibration (full features)
    for model_name in ("LogisticRegression", "RandomForest", "MLP"):
        sub = tab_seed[(tab_seed["model"] == model_name) & (tab_seed["feature_family"] == "full")].sort_values("seed")
        stats_out["rq_d_platt_calibration"][model_name] = {
            "brier_platt_vs_raw": _paired_summary(sub["brier_platt"].to_numpy(), sub["brier"].to_numpy(), margin=0.002),
            "ece_platt_vs_raw": _paired_summary(sub["ece_platt"].to_numpy(), sub["ece"].to_numpy(), margin=0.005),
        }

    # Secondary DDM vs static RF full
    rf_full = tab_seed[(tab_seed["model"] == "RandomForest") & (tab_seed["feature_family"] == "full")].set_index("seed")
    ddm_idx = ddm_seed.set_index("seed")
    stats_out["secondary_ddm_vs_static_rf"] = {
        "ap": _paired_summary(ddm_idx["ap"].to_numpy(), rf_full.loc[ddm_idx.index, "ap"].to_numpy()),
        "recall_at_5pct": _paired_summary(ddm_idx["recall_at_5pct"].to_numpy(), rf_full.loc[ddm_idx.index, "recall_at_5pct"].to_numpy()),
        "brier": _paired_summary(ddm_idx["brier"].to_numpy(), rf_full.loc[ddm_idx.index, "brier"].to_numpy()),
        "f1": _paired_summary(ddm_idx["f1"].to_numpy(), rf_full.loc[ddm_idx.index, "f1"].to_numpy()),
        "mean_drift_events": float(ddm_seed["n_drift_events"].mean()),
    }

    # ------------------------------------------------------------------
    # 3. Per-Timestep Diagnostics (t=35..49) & Failing vs Non-Failing Windows
    # ------------------------------------------------------------------
    primary_specs = [
        ("LogisticRegression", "full", "base", "none"),
        ("RandomForest", "local", "base", "none"),
        ("RandomForest", "full", "base", "none"),
        ("MLP", "full", "base", "none"),
        ("GraphSAGEBinaryStrict", "local", "base", "none"),
        ("GraphSAGEBinaryStrict", "full", "base", "none"),
        ("AdaptiveRFDrift_DDM", "full", "prequential_ddm", "none"),
    ]
    ts_diag_parts = []
    for model, fam, ctrl, reg in primary_specs:
        sub = all_ts[
            (all_ts["model"] == model)
            & (all_ts["feature_family"] == fam)
            & (all_ts["control"] == ctrl)
            & (all_ts["graph_regime"] == reg)
        ]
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
        agg.insert(0, "config", f"{model}_{fam}")
        ts_diag_parts.append(agg)

    ts_diag_df = pd.concat(ts_diag_parts, ignore_index=True)
    ts_diag_df.to_csv(OUTPUT_DIR / "per_timestep_diagnostics.csv", index=False)

    # Compare RF_full low-recall / zero-recall episodes (t in {43,45,47,48}) vs remaining windows
    rf_ts = ts_diag_df[ts_diag_df["config"] == "RandomForest_full"].copy()
    low_rec_mask = rf_ts["recall"] < 0.10
    stats_out["temporal_failure_diagnostics"] = {
        "rf_full_low_recall_timesteps": rf_ts.loc[low_rec_mask, "timestep"].astype(int).tolist(),
        "low_recall_mean_n_illicit": float(rf_ts.loc[low_rec_mask, "n_illicit"].mean()) if low_rec_mask.any() else float("nan"),
        "other_mean_n_illicit": float(rf_ts.loc[~low_rec_mask, "n_illicit"].mean()),
        "low_recall_mean_prevalence": float(rf_ts.loc[low_rec_mask, "prevalence"].mean()) if low_rec_mask.any() else float("nan"),
        "other_mean_prevalence": float(rf_ts.loc[~low_rec_mask, "prevalence"].mean()),
        "low_recall_mean_ap": float(rf_ts.loc[low_rec_mask, "ap"].mean()) if low_rec_mask.any() else float("nan"),
        "other_mean_ap": float(rf_ts.loc[~low_rec_mask, "ap"].mean()),
        "low_recall_mean_r5": float(rf_ts.loc[low_rec_mask, "recall_at_5pct"].mean()) if low_rec_mask.any() else float("nan"),
        "other_mean_r5": float(rf_ts.loc[~low_rec_mask, "recall_at_5pct"].mean()),
        "low_recall_mean_prob": float(rf_ts.loc[low_rec_mask, "mean_prob"].mean()) if low_rec_mask.any() else float("nan"),
        "other_mean_prob": float(rf_ts.loc[~low_rec_mask, "mean_prob"].mean()),
        "spearman_ap_vs_prevalence": {
            "rho": float(stats.spearmanr(rf_ts["ap"], rf_ts["prevalence"]).statistic),
            "p": float(stats.spearmanr(rf_ts["ap"], rf_ts["prevalence"]).pvalue),
        },
        "spearman_recall_vs_n_illicit": {
            "rho": float(stats.spearmanr(rf_ts["recall"], rf_ts["n_illicit"]).statistic),
            "p": float(stats.spearmanr(rf_ts["recall"], rf_ts["n_illicit"]).pvalue),
        },
    }

    # ------------------------------------------------------------------
    # 4. Calibration Bins (Reliability Curves)
    # ------------------------------------------------------------------
    tab_probs = np.load(OUTPUT_DIR / "tabular_mean_probs.npz")
    y_test = tab_probs["labels"]
    cal_rows = []
    for key, label in (
        ("LogisticRegression__full__base", "LR (Full)"),
        ("RandomForest__local__base", "RF (Local)"),
        ("RandomForest__full__base", "RF (Full)"),
        ("MLP__full__base", "MLP (Full)"),
    ):
        for b in calibration_curve_bins(y_test, tab_probs[key], n_bins=10):
            cal_rows.append({"model_label": label, **b})

    # Mean GraphSAGE probabilities from saved per-seed .npy files
    probs_dir = OUTPUT_DIR / "graphsage_probs"
    for fam, label in (("local", "GraphSAGE (Local, Real)"), ("full", "GraphSAGE (Full, Real)")):
        files = sorted(probs_dir.glob(f"{fam}__none__seed*.npy"))
        if files:
            mean_p = np.mean([np.load(f) for f in files], axis=0)
            for b in calibration_curve_bins(y_test, mean_p, n_bins=10):
                cal_rows.append({"model_label": label, **b})

    pd.DataFrame(cal_rows).to_csv(OUTPUT_DIR / "calibration_bins.csv", index=False)
    (OUTPUT_DIR / "statistical_tests.json").write_text(json.dumps(stats_out, indent=2) + "\n")

    print("Statistical synthesis complete.")
    print(master_df[["model", "feature_family", "graph_regime", "ap_mean", "recall_at_5pct_mean", "brier_mean", "f1_mean"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
