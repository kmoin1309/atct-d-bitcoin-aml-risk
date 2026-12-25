"""QRD 2027 Stage 6: Generate Publication-Quality Figures (PDF + high-DPI PNG)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

RESULTS_DIR = Path("results/qrd2027")
FIG_DIR = Path("figures/qrd2027")

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.2,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.bbox": "tight",
})

PALETTE = {
    "RF (Full)": "#1b4f72",
    "RF (Local)": "#2e86c1",
    "MLP (Full)": "#7d3c98",
    "LR (Full)": "#d35400",
    "GraphSAGE (Full, Real)": "#1e8449",
    "GraphSAGE (Local, Real)": "#52be80",
    "DDM (Prequential, Delayed Labels)": "#566573",
}


def _save(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)


def fig1_timeline_protocol() -> None:
    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    rows = [
        ("Fold 1 (CV)", [(1, 18, "#2e86c1", "Rolling Train", "1–18"), (19, 22, "#e67e22", "Rolling Val", "19–22")]),
        ("Fold 2 (CV)", [(1, 22, "#2e86c1", None, "1–22"), (23, 26, "#e67e22", None, "23–26")]),
        ("Fold 3 (CV)", [(1, 26, "#2e86c1", None, "1–26"), (27, 30, "#e67e22", None, "27–30")]),
        ("Fold 4 (CV)", [(1, 30, "#2e86c1", None, "1–30"), (31, 34, "#e67e22", None, "31–34")]),
        ("Final Frozen", [(1, 34, "#1b4f72", "Final Fit + Screen (t ≤ 34)", "t = 1–34"),
                          (35, 49, "#c0392b", "Held-Out Test (t = 35–49)", "t = 35–49")]),
    ]
    y_pos = np.arange(len(rows))[::-1]
    seen_labels = set()
    for y, (_, segs) in zip(y_pos, rows):
        for start, end, color, lbl, txt in segs:
            width = end - start + 1
            rect = patches.FancyBboxPatch(
                (start - 0.45, y - 0.30), width - 0.1, 0.60,
                boxstyle="round,pad=0.02,rounding_size=0.14",
                facecolor=color, edgecolor="white", linewidth=0.8,
                label=lbl if (lbl and lbl not in seen_labels) else None,
            )
            if lbl:
                seen_labels.add(lbl)
            ax.add_patch(rect)
            fs = 6.7 if width <= 4 else 7.6
            ax.text(start + width / 2.0 - 0.5, y, txt,
                    ha="center", va="center", color="white", fontsize=fs, fontweight="bold")
    ax.axvline(34.5, color="#2c3e50", linestyle="--", linewidth=1.1)
    ax.text(34.9, 4.15, "Chronological Cutoff (τ = 34)", fontsize=8.0, color="#2c3e50", fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0, 50.5)
    ax.set_ylim(-0.65, 4.65)
    ax.set_xlabel("Elliptic Snapshot Timestep (t)")
    ax.set_title("Leakage-Audited Expanding-Window Validation and Frozen Evaluation Protocol", pad=28)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=4, frameon=True, framealpha=0.95, fontsize=7.4)
    ax.grid(axis="y", visible=False)
    _save(fig, "fig1_timeline_protocol")


def fig2_prevalence_support() -> None:
    df = pd.read_csv(RESULTS_DIR / "bowtie_summary.csv")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.4, 4.2), sharex=True)

    train = df[df["split"] == "train"]
    test = df[df["split"] == "test"]

    ax1.axvspan(42.5, 49.5, color="#fadbd8", alpha=0.45, zorder=0, label="Post-t=42 Shift Window (t=43–49)")
    ax1.bar(train["timestep"], train["n_labeled"], color="#5dade2", alpha=0.88, label="Labeled (Train, t ≤ 34)")
    ax1.bar(test["timestep"], test["n_labeled"], color="#cb4335", alpha=0.80, label="Labeled (Test, t ≥ 35)")
    ax1.axvline(34.5, color="#2c3e50", linestyle="--", linewidth=1.0)
    ax1.set_ylabel("Labeled Transactions")
    ax1.set_ylim(0, 2700)
    ax1.set_title("Elliptic Snapshot Labeled Support and Illicit Prevalence Across Timesteps 1–49")
    ax1.legend(loc="upper right", ncol=2, frameon=True, fontsize=7.5)

    ax2.axvspan(42.5, 49.5, color="#fadbd8", alpha=0.45, zorder=0)
    ax2.plot(df["timestep"], df["illicit_prevalence"] * 100.0, marker="o", markersize=3.5, linewidth=1.4, color="#1b4f72")
    ax2.axvline(34.5, color="#2c3e50", linestyle="--", linewidth=1.0)

    # Clean non-overlapping callouts illustrating both contraction (t=45,46) and rebound (t=49)
    callouts = [
        (43, (35.5, 22.0), "t=43 (n+=24)"),
        (45, (38.0, 33.0), "t=45–46 (n+=5, 2)"),
        (49, (43.8, 22.5), "t=49 rebound\n(n+=56, 11.8%)"),
    ]
    for t_hl, xytext, text in callouts:
        row = df[df["timestep"] == t_hl].iloc[0]
        ax2.scatter([t_hl], [row["illicit_prevalence"] * 100.0], color="#c0392b", s=40, zorder=5)
        ax2.annotate(
            text,
            xy=(t_hl, row["illicit_prevalence"] * 100.0),
            xytext=xytext,
            fontsize=7.3,
            color="#922b21",
            arrowprops=dict(arrowstyle="->", color="#922b21", lw=0.8),
        )
    ax2.set_ylabel("Illicit Prevalence (%)")
    ax2.set_xlabel("Elliptic Snapshot Timestep (t)")
    ax2.set_xlim(0, 50)
    ax2.set_ylim(-1.0, 39.5)
    fig.tight_layout()
    _save(fig, "fig2_prevalence_support")


def fig3_temporal_reliability() -> None:
    df = pd.read_csv(RESULTS_DIR / "per_timestep_diagnostics.csv")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.4, 5.1), sharex=True)

    series_specs = [
        ("RandomForest_full", "RF (Full)", "-o", 1.5),
        ("RandomForest_local", "RF (Local)", "--s", 1.3),
        ("MLP_full", "MLP (Full)", "-.^", 1.3),
        ("GraphSAGEBinaryStrict_full", "GraphSAGE (Full, Real)", "-D", 1.3),
        ("GraphSAGEBinaryStrict_local", "GraphSAGE (Local, Real)", ":d", 1.3),
        ("LogisticRegression_full", "LR (Full)", ":x", 1.2),
        ("AdaptiveRFDrift_DDM_full", "DDM (Prequential, Delayed Labels)", "--*", 1.5),
    ]
    for cfg, lbl, style, lw in series_specs:
        sub = df[df["config"] == cfg].sort_values("timestep")
        if sub.empty:
            continue
        ax1.plot(sub["timestep"], sub["ap"], style, markersize=4.2, linewidth=lw, label=lbl, color=PALETTE[lbl])
        ax2.plot(sub["timestep"], sub["recall_at_5pct"], style, markersize=4.2, linewidth=lw, label=lbl, color=PALETTE[lbl])

    for ax in (ax1, ax2):
        ax.axvspan(42.5, 49.5, color="#fadbd8", alpha=0.40, zorder=0)
        ax.axvline(42.5, color="#922b21", linestyle=":", linewidth=1.0)

    ax1.text(46.0, 0.94, "Post-t=42 Regime\n(t = 43–49)", ha="center", va="top", fontsize=7.6, color="#922b21", fontweight="bold")
    ax1.set_ylabel("Average Precision (AP)")
    ax1.set_ylim(-0.03, 1.05)
    ax1.set_title("Per-Timestep Temporal Reliability Across Held-Out Windows (t = 35–49)", pad=40)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.28), ncol=3, frameon=True, framealpha=0.95, fontsize=7.3)

    ax2.set_ylabel("Recall@5% Review Capacity")
    ax2.set_xlabel("Held-Out Snapshot Timestep (t)")
    ax2.set_ylim(-0.03, 1.05)
    ax2.set_xticks(range(35, 50))
    fig.tight_layout()
    _save(fig, "fig3_temporal_reliability")


def fig4_calibration_reliability() -> None:
    df = pd.read_csv(RESULTS_DIR / "calibration_bins.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.5))

    ax1.plot([0, 1], [0, 1], "k--", linewidth=1.0, label="Perfect")
    for lbl in ("RF (Full)", "RF (Local)", "MLP (Full)", "LR (Full)", "GraphSAGE (Full, Real)", "GraphSAGE (Local, Real)"):
        sub = df[(df["model_label"] == lbl) & (df["count"] > 0)]
        if sub.empty:
            continue
        short = lbl.replace(", Real", "")
        ax1.plot(sub["mean_prob"], sub["observed_rate"], marker="o", markersize=3.8, linewidth=1.35, label=short, color=PALETTE[lbl])
    ax1.set_xlabel("Mean Predicted Illicit Probability")
    ax1.set_ylabel("Observed Illicit Frequency")
    ax1.set_title("A. Reliability Diagrams (t = 35–49)", pad=10)
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1.02)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=7.0, frameon=True)

    master = pd.read_csv(RESULTS_DIR / "master_results.csv")
    selected = [
        ("RF (Full)", ("RandomForest", "full", "base", "none")),
        ("RF (Local)", ("RandomForest", "local", "base", "none")),
        ("MLP (Full)", ("MLP", "full", "base", "none")),
        ("GraphSAGE (Full)", ("GraphSAGEBinaryStrict", "full", "base", "none")),
        ("GraphSAGE (Local)", ("GraphSAGEBinaryStrict", "local", "base", "none")),
        ("LR (Full)", ("LogisticRegression", "full", "base", "none")),
    ]
    labels, means, errs = [], [], []
    for lbl, (m, f, c, g) in selected:
        sub = master[(master["model"] == m) & (master["feature_family"] == f) & (master["control"] == c) & (master["graph_regime"] == g)]
        if sub.empty:
            continue
        r = sub.iloc[0]
        labels.append(lbl)
        means.append(r["brier_mean"])
        errs.append([r["brier_mean"] - r["brier_seed_ci_low"], r["brier_seed_ci_high"] - r["brier_mean"]])

    y = np.arange(len(labels))
    errs_arr = np.asarray(errs).T if errs else np.zeros((2, 0))
    colors = ["#1b4f72", "#2e86c1", "#7d3c98", "#1e8449", "#52be80", "#d35400"][:len(labels)]
    ax2.barh(y, means, xerr=errs_arr, color=colors, alpha=0.88, capsize=3)
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels)
    ax2.invert_yaxis()
    ax2.set_xlabel("Brier Score (Lower is Better)")
    ax2.set_title("B. Probabilistic Accuracy (95% Seed CI)", pad=10)
    fig.tight_layout()
    _save(fig, "fig4_calibration_reliability")


def fig5_relational_ablation() -> None:
    stats_data = json.loads((RESULTS_DIR / "statistical_tests.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.6))

    items = []
    for fam, fam_lbl in (("local", "Local (93)"), ("full", "Full (165)")):
        pert_map = stats_data["rq_b_graph_perturbations"].get(fam, {})
        for pert, pert_lbl in (
            ("degree_preserving_vs_real", "Deg-Preserved"),
            ("edge_shuffle_vs_real", "Dest-Permuted"),
            ("edge_removed_vs_real", "Edge-Removed"),
        ):
            if pert in pert_map:
                d = pert_map[pert]["ap"]
                items.append((f"{fam_lbl}\n{pert_lbl}", d["delta_mean"], d["seed_bootstrap_95_ci"][0], d["seed_bootstrap_95_ci"][1], fam))

    y = np.arange(len(items))
    means = [x[1] for x in items]
    lo = [x[1] - x[2] for x in items]
    hi = [x[3] - x[1] for x in items]
    colors = ["#2e86c1" if x[4] == "local" else "#1e8449" for x in items]
    ax1.axvline(0.0, color="black", linewidth=0.9, linestyle="--")
    ax1.axhline(2.5, color="#bdc3c7", linewidth=0.8, linestyle=":")
    ax1.errorbar(means, y, xerr=[lo, hi], fmt="o", color="#1b4f72", ecolor="#2c3e50", elinewidth=1.4, capsize=3)
    for yi, mi, col in zip(y, means, colors):
        ax1.scatter([mi], [yi], color=col, s=44, zorder=5)
    ax1.set_yticks(y)
    ax1.set_yticklabels([x[0] for x in items], fontsize=7.6)
    ax1.invert_yaxis()
    ax1.set_xlabel("Paired ΔAP vs. Real Graph (95% Seed CI)")
    ax1.set_title("A. Explicit Adjacency Sensitivity (GraphSAGE)", pad=18)

    rf_ctrl = stats_data["rq_a_topology_controls"]["RandomForest"]
    c_items = []
    for key, lbl in (
        ("base_plus_timestep_vs_base", "+ Timestep"),
        ("base_plus_topo_unadj_vs_base", "+ 7 Granger Topo"),
        ("base_plus_topo_all55_vs_base", "+ All 55 Topo"),
        ("base_plus_random_context_vs_base", "+ Random Context"),
    ):
        d = rf_ctrl[key]["ap"]
        c_items.append((lbl, d["delta_mean"], d["seed_bootstrap_95_ci"][0], d["seed_bootstrap_95_ci"][1]))

    y2 = np.arange(len(c_items))
    m2 = [x[1] for x in c_items]
    lo2 = [x[1] - x[2] for x in c_items]
    hi2 = [x[3] - x[1] for x in c_items]
    ax2.axvspan(-0.005, 0.005, color="#d5f5e3", alpha=0.55, label="TOST Equivalence Margin (±0.005)")
    ax2.axvline(0.0, color="black", linewidth=0.9, linestyle="--")
    ax2.errorbar(m2, y2, xerr=[lo2, hi2], fmt="s", color="#922b21", ecolor="#2c3e50", elinewidth=1.4, capsize=3)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([x[0] for x in c_items], fontsize=7.8)
    ax2.invert_yaxis()
    ax2.set_xlim(-0.0056, 0.0056)
    ax2.set_xlabel("Paired ΔAP vs. Full RF Baseline (95% Seed CI)")
    ax2.set_title("B. Snapshot Context Controls (Random Forest)", pad=18)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.11), fontsize=7.2, frameon=True)

    fig.tight_layout()
    _save(fig, "fig5_relational_ablation")


def main() -> None:
    fig1_timeline_protocol()
    fig2_prevalence_support()
    fig3_temporal_reliability()
    fig4_calibration_reliability()
    fig5_relational_ablation()
    print(f"Regenerated 5 polished publication figures in {FIG_DIR}/")


if __name__ == "__main__":
    main()
