"""QRD 2027 v2 Stage 6: Generate Publication-Quality Vector Figures (PDF + 300 DPI PNG)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

V2_DIR = Path("results/qrd2027_v2")
LEAK_DIR = Path("results/qrd2027_v2_leakage_sensitivity")
FIG_DIR = Path("figures/qrd2027_v2")

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.0,
    "axes.titlesize": 9.6,
    "axes.labelsize": 8.9,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.bbox": "tight",
})


def _save(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)


def fig1_info_availability_protocol() -> None:
    """Formal two-panel diagram: (A) Intra-snapshot information horizons, (B) Chronological split."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.6, 5.7), gridspec_kw={"height_ratios": [1.22, 1.0]})

    # Panel A: Intra-snapshot temporal information availability inside a single biweekly window t
    ax1.set_xlim(0, 102)
    ax1.set_ylim(0, 11.2)
    ax1.axis("off")
    ax1.set_title("(A) Temporal Information Availability Within an Elliptic Snapshot $G_t$", loc="left", fontweight="bold", pad=8)

    # Top horizon boxes cleanly separated above y=7.6
    b1 = patches.FancyBboxPatch((2.5, 7.6), 30.0, 2.2, boxstyle="round,pad=0.15", facecolor="#eafaf1", edgecolor="#1e8449", lw=1.0, zorder=3)
    ax1.add_patch(b1)
    ax1.text(17.5, 8.7, "Temporally Admissible ($\\leq \\tau_u$):\n18 tx + 30 in-tx + $p\\to u$\n(shared-addr limit, Sec. 3.2)",
             ha="center", va="center", fontsize=6.9, color="#145a32", zorder=4)

    b2 = patches.FancyBboxPatch((34.5, 7.6), 27.5, 2.2, boxstyle="round,pad=0.15", facecolor="#fef5e7", edgecolor="#d35400", lw=1.0, zorder=3)
    ax1.add_patch(b2)
    ax1.text(48.25, 8.7, "Released Benchmark (Task):\n$<3$h $G_t$ + block-575,059\n72 addr & 30 fwd-tx cols",
             ha="center", va="center", fontsize=6.9, color="#873600", zorder=4)

    b3 = patches.FancyBboxPatch((64.0, 7.6), 34.0, 2.2, boxstyle="round,pad=0.15", facecolor="#f5eef8", edgecolor="#7d3c98", lw=1.0, zorder=3)
    ax1.add_patch(b3)
    ax1.text(81.0, 8.7, "Adaptive Label Delay $\\Delta$:\nSimulated $\\Delta \\in \\{1,2,4\\}$ snaps\n(Live AML: often months–years)",
             ha="center", va="center", fontsize=6.9, color="#4a235a", zorder=4)

    # Vertical timeline markers stopping cleanly at box bottoms (y=7.45)
    for x, x_lbl, ha, col, lbl in [
        (33.5, 33.5, "center", "#1e8449", "Broadcast $\\tau_u$"),
        (63.0, 62.5, "right", "#2980b9", "Snapshot Close $T_t$"),
        (82.0, 82.0, "center", "#7d3c98", "Delayed Labels $T_t + \\Delta$"),
    ]:
        ax1.plot([x, x], [2.1, 7.4], color=col, ls=":", lw=1.2, zorder=2)
        ax1.text(x_lbl, 10.25, lbl, ha=ha, va="bottom", fontsize=7.4, color=col, fontweight="bold")

    # Biweekly window container [T_{t-1}, T_t]
    win_box = patches.FancyBboxPatch((6.0, 2.35), 57.0, 4.35, boxstyle="round,pad=0.1,rounding_size=0.2",
                                     facecolor="#ebf5fb", edgecolor="#2980b9", lw=1.1, zorder=1)
    ax1.add_patch(win_box)
    ax1.text(34.5, 6.28, "Snapshot $G_t$ ($<3$h component; $\\approx 2$-wk spacing; 0 cross-snap edges)",
             ha="center", va="center", fontsize=6.1, color="#1b4f72", fontweight="bold", zorder=3)

    # Physical timeline spine
    ax1.annotate("", xy=(94.5, 4.35), xytext=(3.0, 4.35), arrowprops=dict(arrowstyle="->", lw=1.4, color="#2c3e50"), zorder=2)
    ax1.text(95.2, 4.35, "Time", va="center", ha="left", fontsize=7.6, color="#2c3e50", fontweight="bold")

    # Nodes: parent p -> tx u -> future child v
    events = [
        (14.5, 4.35, "#2e86c1", "$p$ (parent)\n$\\tau_p < \\tau_u$"),
        (33.5, 4.35, "#1b4f72", "$u$ (target tx)\nBroadcast $\\tau_u$"),
        (53.5, 4.35, "#c0392b", "$v$ (future child)\n$\\tau_v \\in (\\tau_u, T_t]$"),
    ]
    for x, y, col, lbl in events:
        ax1.scatter([x], [y], s=75, color=col, zorder=5, edgecolors="white", lw=0.9)
        ax1.text(x, 3.85, lbl, ha="center", va="top", fontsize=7.1, color=col, fontweight="bold", zorder=4)

    # Directed UTXO edges p -> u and u -> v cleanly between timeline and window header
    ax1.annotate("", xy=(31.2, 4.65), xytext=(16.8, 4.65),
                 arrowprops=dict(arrowstyle="->", lw=1.5, color="#1e8449"), zorder=4)
    ax1.text(24.0, 4.95, "Parent $p\\to u$", ha="center", va="bottom", fontsize=7.0, color="#1e8449", fontweight="bold", zorder=4)

    ax1.annotate("", xy=(51.2, 4.65), xytext=(35.8, 4.65),
                 arrowprops=dict(arrowstyle="->", lw=1.5, color="#c0392b", ls="--"), zorder=4)
    ax1.text(43.5, 4.95, "Future spend $u\\to v$\n(81.6% of nodes)", ha="center", va="bottom", fontsize=6.8, color="#c0392b", fontweight="bold", zorder=4)

    ax1.text(50, 0.85, "Note: 75.31% of test transactions ($50{,}834 / 67{,}504$) remain unknown at $T_t$ and enter the full-stream review queue alongside labeled transactions.",
             ha="center", va="center", fontsize=7.2, style="italic", color="#34495e")

    # Panel B: Chronological Validation & Previously Examined Evaluation Protocol
    rows = [
        ("Fold 1 (CV)", [(1, 18, "#2e86c1", "Rolling Train (t≤34)", "1–18"), (19, 22, "#e67e22", "Rolling Val (t≤34)", "19–22")]),
        ("Fold 2 (CV)", [(1, 22, "#2e86c1", None, "1–22"), (23, 26, "#e67e22", None, "23–26")]),
        ("Fold 3 (CV)", [(1, 26, "#2e86c1", None, "1–26"), (27, 30, "#e67e22", None, "27–30")]),
        ("Fold 4 (CV)", [(1, 30, "#2e86c1", None, "1–30"), (31, 34, "#e67e22", None, "31–34")]),
        ("Chronological\nEval (v2)", [
            (1, 34, "#1b4f72", "Final Fit + Screen (t≤34)", "t = 1–34"),
            (35, 42, "#27ae60", "Pre-Shutdown (t=35–42)", "35–42"),
            (43, 49, "#c0392b", "Post-Shutdown (t=43–49)*", "43–49"),
        ]),
    ]
    y_pos = np.arange(len(rows))[::-1]
    seen = set()
    for y, (_, segs) in zip(y_pos, rows):
        for start, end, col, lbl, txt in segs:
            width = end - start + 1
            rect = patches.FancyBboxPatch(
                (start - 0.45, y - 0.31), width - 0.1, 0.62,
                boxstyle="round,pad=0.02,rounding_size=0.14",
                facecolor=col, edgecolor="white", linewidth=0.8,
                label=lbl if (lbl and lbl not in seen) else None,
            )
            if lbl:
                seen.add(lbl)
            ax2.add_patch(rect)
            fs = 6.6 if width <= 4 else 7.3
            ax2.text(start + width / 2.0 - 0.5, y, txt,
                     ha="center", va="center", color="white", fontsize=fs, fontweight="bold")
    ax2.axvline(34.5, color="#2c3e50", linestyle="--", linewidth=1.1)
    ax2.axvline(42.5, color="#922b21", linestyle=":", linewidth=1.0)
    # Place annotation cleanly in open right-hand whitespace (y=2.85)
    ax2.text(35.3, 2.85, "Cutoff τ = 34\n(0 cross-snapshot edges)", fontsize=7.4, color="#2c3e50", fontweight="bold", va="center")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([r[0] for r in rows])
    ax2.set_xlim(0, 50.5)
    ax2.set_ylim(-0.65, 4.65)
    ax2.set_xlabel("Elliptic Snapshot Timestep ($t$)  [*t=43–49 breakpoint retrospectively identified; t=35–49 previously examined]")
    ax2.set_title("(B) Expanding-Window Training Validation ($t\\leq 34$) and Chronological Evaluation Suffix ($t=35$–$49$)", loc="left", fontweight="bold", pad=34)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.24), ncol=3, frameon=True, framealpha=0.95, fontsize=7.0)
    ax2.grid(axis="y", visible=False)

    fig.tight_layout(h_pad=1.2)
    _save(fig, "fig1_info_availability_protocol")


def fig2_bowtie_and_macro_controls() -> None:
    """Two-panel figure: (A) Bow-tie DAG anchor degeneracy, (B) Macro-context controls across 4 models."""
    anchor_df = pd.read_csv(V2_DIR / "bowtie_anchor_sensitivity.csv")
    ctrl_df = pd.read_csv(V2_DIR / "topology_controls_per_seed.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.35), gridspec_kw={"width_ratios": [1.05, 1.15]})

    ax1.plot(anchor_df["timestep"], anchor_df["lex_max_out"] * 100, label="OUT (lex-max txId)", color="#1b4f72", lw=1.4)
    ax1.plot(anchor_df["timestep"], anchor_df["lex_min_out"] * 100, label="OUT (lex-min txId)", color="#e67e22", lw=1.3, ls="--")
    ax1.plot(anchor_df["timestep"], anchor_df["max_out_degree_out"] * 100, label="OUT (max out-deg)", color="#1e8449", lw=1.2, ls=":")
    ax1.plot(anchor_df["timestep"], anchor_df["max_in_degree_in"] * 100, label="IN (max in-deg)", color="#c0392b", lw=1.1, alpha=0.8)
    ax1.set_xlabel("Elliptic Snapshot Timestep ($t$)")
    ax1.set_ylabel("Assigned Node Share (%)")
    ax1.set_title("(A) Bow-Tie Ill-Posedness on Strict DAGs\n($|\\mathrm{GSCC}|=1$ across all 49 snapshots)", fontweight="bold")
    ax1.legend(loc="upper right", fontsize=6.9, frameon=True, framealpha=0.95)
    ax1.annotate("t=6: 19.1% vs 0.25%\n($r_{\\mathrm{OUT}}=-0.003$)", xy=(6, 19.06), xytext=(15, 29),
                 arrowprops=dict(arrowstyle="->", lw=0.8, color="#1b4f72"), fontsize=6.9, color="#1b4f72", fontweight="bold")

    controls = [
        ("base_plus_timestep", "+Timestep"),
        ("base_plus_dag_invariants", "+DAG Inv (12)"),
        ("base_plus_dag_size_free", "+DAG Non-1/|V|"),
        ("base_plus_topo_unadj", "+Leg. 7 Grang."),
        ("base_plus_topo_all55", "+Leg. 55 Topo"),
        ("base_plus_random_context", "+Random (12)"),
    ]
    models = [
        ("LogisticRegression", "LR", "#d35400"),
        ("RandomForest", "RF", "#1b4f72"),
        ("HistGradientBoosting", "HistGBDT", "#1e8449"),
        ("MLP", "MLP", "#7d3c98"),
    ]
    x = np.arange(len(controls))
    w = 0.19
    for idx, (m_key, m_lbl, col) in enumerate(models):
        sub = ctrl_df[ctrl_df["model"] == m_key]
        base_map = sub[sub["control"] == "base"].set_index("seed")["ap"]
        means, lo_errs, hi_errs = [], [], []
        for c_key, _ in controls:
            c_map = sub[sub["control"] == c_key].set_index("seed")["ap"]
            deltas = (c_map - base_map).to_numpy()
            mu = float(deltas.mean())
            if np.std(deltas) > 1e-12:
                rng = np.random.default_rng(0)
                boots = rng.choice(deltas, size=(3000, len(deltas)), replace=True).mean(axis=1)
                lo, hi = float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))
            else:
                lo, hi = mu, mu
            means.append(mu)
            lo_errs.append(max(0.0, mu - lo))
            hi_errs.append(max(0.0, hi - mu))
        offset = (idx - 1.5) * w
        ax2.bar(x + offset, means, width=w, color=col, alpha=0.88, label=m_lbl,
                yerr=[lo_errs, hi_errs], capsize=1.5, error_kw={"lw": 0.7})

    ax2.axhline(0.0, color="#2c3e50", lw=0.9)
    ax2.axhspan(-0.005, 0.005, color="#d5f5e3", alpha=0.55, zorder=0, label="Tol. ±0.005")
    ax2.set_xticks(x)
    ax2.set_xticklabels([c[1] for c in controls], rotation=24, ha="right", fontsize=7.2)
    ax2.set_ylabel("$\\Delta$ Average Precision vs. Base (165)")
    ax2.set_title("(B) Macro-Context Controls Across 4 Models\n(10-seed paired $\\Delta$AP with 95% CIs)", fontweight="bold")
    ax2.legend(loc="lower left", ncol=2, fontsize=6.8, frameon=True, framealpha=0.95)

    fig.tight_layout()
    _save(fig, "fig2_bowtie_and_macro_controls")


def fig3_graphsage_depth_direction() -> None:
    """Two-panel GraphSAGE mechanism audit: (A) Depth x Perturbation on local, (B) Directionality & Full reversal."""
    m_df = pd.read_csv(V2_DIR / "master_results_v2.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.55))

    def _get(model, fam, reg):
        sub = m_df[(m_df["model"] == model) & (m_df["feature_family"] == fam) & (m_df["graph_regime"] == reg)]
        if not len(sub):
            return np.nan, 0.0, 0.0
        r = sub.iloc[0]
        return float(r["ap_mean"]), max(0.0, float(r["ap_mean"] - r["ap_seed_ci_low"])), max(0.0, float(r["ap_seed_ci_high"] - r["ap_mean"]))

    depths = [1, 2, 3]
    x = np.arange(len(depths))
    w = 0.27
    for idx, (reg, lbl, col) in enumerate([
        ("none", "Real Graph", "#1b4f72"),
        ("edge_removed", "Edges Removed", "#27ae60"),
        ("degree_preserving", "Deg.-Pres. Rewired", "#e67e22"),
    ]):
        vals, lo_e, hi_e = [], [], []
        for d in depths:
            v, lo, hi = _get(f"GraphSAGE_{d}L_bidirectional", "local", reg)
            vals.append(v)
            lo_e.append(lo)
            hi_e.append(hi)
        mask = np.isfinite(vals)
        ax1.bar(x[mask] + (idx - 1) * w, np.asarray(vals)[mask], width=w, color=col, alpha=0.88,
                label=lbl, yerr=[np.asarray(lo_e)[mask], np.asarray(hi_e)[mask]], capsize=2.2, error_kw={"lw": 0.9})

    rf_loc = _get("RandomForest", "local", "none")[0]
    hgb_loc = _get("HistGradientBoosting", "local", "none")[0]
    ax1.axhline(rf_loc, color="#2c3e50", ls="--", lw=1.0, label=f"RF (Local) = {rf_loc:.3f}")
    if np.isfinite(hgb_loc):
        ax1.axhline(hgb_loc, color="#7d3c98", ls=":", lw=1.1, label=f"HistGBDT (Local) = {hgb_loc:.3f}")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["1-Layer", "2-Layer", "3-Layer"])
    ax1.set_ylabel("Pooled Average Precision (AP)")
    ax1.set_ylim(0.50, 0.85)
    ax1.set_title("(A) Depth & Graph-Removal Effect on Local (93)\n(Bidirectional Mean-SAGE, 10 seeds)", fontweight="bold")
    ax1.legend(loc="lower right", fontsize=6.6, frameon=True, framealpha=0.95)

    specs_b = [
        ("2L Back (Parent)", "GraphSAGE_2L_backward", "local", "none", "#1e8449"),
        ("2L Fwd (Child)", "GraphSAGE_2L_forward", "local", "none", "#e67e22"),
        ("2L Bidir (Real)", "GraphSAGE_2L_bidirectional", "local", "none", "#2e86c1"),
        ("2L Dual (In+Out)", "GraphSAGE_2L_directed_dual", "local", "none", "#1b4f72"),
        ("3L Dual (In+Out)", "GraphSAGE_3L_directed_dual", "local", "none", "#5b2c6f"),
        ("3L Full (Real)", "GraphSAGE_3L_bidirectional", "full", "none", "#145a32"),
        ("3L Full (Rew.)", "GraphSAGE_3L_bidirectional", "full", "degree_preserving", "#d35400"),
        ("3L Full (NoEdge)", "GraphSAGE_3L_bidirectional", "full", "edge_removed", "#c0392b"),
    ]
    xb = np.arange(len(specs_b))
    for i, (lbl, mod, fam, reg, col) in enumerate(specs_b):
        v, lo, hi = _get(mod, fam, reg)
        ax2.bar(i, v, width=0.60, color=col, alpha=0.88, yerr=[[lo], [hi]], capsize=2.2, error_kw={"lw": 0.9})
        ax2.text(i, v + hi + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    ax2.axvline(4.5, color="#7f8c8d", ls="--", lw=0.9)
    ax2.text(2.0, 0.818, "Local (93) Directionality", ha="center", fontsize=7.3, color="#1b4f72", fontweight="bold")
    ax2.text(6.0, 0.818, "Full (165) Reversal", ha="center", fontsize=7.3, color="#922b21", fontweight="bold")
    ax2.set_xticks(xb)
    ax2.set_xticklabels([s[0] for s in specs_b], rotation=32, ha="right", fontsize=6.8)
    ax2.set_ylabel("Pooled Average Precision (AP)")
    ax2.set_ylim(0.50, 0.85)
    ax2.set_title("(B) Message-Passing Directionality (Local)\nand Feature-Conditioned Sign Reversal (Full)", fontweight="bold")

    fig.tight_layout()
    _save(fig, "fig3_graphsage_depth_direction")


def fig4_full_stream_partial_id() -> None:
    """Two-panel full-stream (N=67,504) audit: (A) Queue composition, (B) Manski bounds vs labeled precision."""
    fs_df = pd.read_csv(V2_DIR / "full_stream_summary_v2.csv")
    m_df = pd.read_csv(V2_DIR / "master_results_v2.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.45))

    caps = [("1pct", "Top-1%\n(675)"), ("2pct", "Top-2%\n(1,350)"), ("5pct", "Top-5%\n(3,375)"), ("10pct", "Top-10%\n(6,750)")]
    rf_fs = fs_df[(fs_df["model"] == "RandomForest") & (fs_df["feature_family"] == "full") & (fs_df["control"] == "base")].iloc[0]
    hgb_fs = fs_df[(fs_df["model"] == "HistGradientBoosting") & (fs_df["feature_family"] == "full") & (fs_df["control"] == "base")].iloc[0]

    x = np.arange(len(caps))
    w = 0.36
    for m_idx, (row, m_lbl, hatch) in enumerate([(rf_fs, "RF (Full)", ""), (hgb_fs, "HistGBDT (Full)", "//")]):
        ill = np.array([row[f"prec_lb_{c}_mean"] * 100 for c, _ in caps])
        lic = np.array([row[f"licit_fp_rate_{c}_mean"] * 100 for c, _ in caps])
        unk = np.array([row[f"unknown_share_{c}_mean"] * 100 for c, _ in caps])
        pos = x + (m_idx - 0.5) * w
        ax1.bar(pos, ill, width=w, color="#1e8449", hatch=hatch, edgecolor="white",
                label="Known Illicit (Prec. LB)" if m_idx == 0 else None)
        ax1.bar(pos, lic, bottom=ill, width=w, color="#c0392b", hatch=hatch, edgecolor="white",
                label="Known Licit (Conf. Licit)" if m_idx == 0 else None)
        ax1.bar(pos, unk, bottom=ill + lic, width=w, color="#aeb6bf", hatch=hatch, edgecolor="white",
                label="Unknown (Unattributed)" if m_idx == 0 else None)
        for i in range(len(caps)):
            y_txt = ill[i] + lic[i] + unk[i] * (0.42 if m_idx == 0 else 0.62)
            ax1.text(pos[i], y_txt, f"{unk[i]:.0f}%", ha="center", va="center", fontsize=6.2, fontweight="bold", color="#1b2631")

    ax1.set_xticks(x)
    ax1.set_xticklabels([c[1] for c in caps], fontsize=7.5)
    ax1.set_ylabel("Share of Full-Stream Queue (%)")
    ax1.set_ylim(0, 106)
    ax1.set_title("(A) Full-Stream Queue Composition ($N=67{,}504$)\n(Solid: RF Full; Hatched: HistGBDT Full)", fontweight="bold")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=6.4, frameon=True)

    rf_lab = m_df[(m_df["model"] == "RandomForest") & (m_df["feature_family"] == "full") & (m_df["control"] == "base")].iloc[0]
    gs_fs = fs_df[(fs_df["model"] == "GraphSAGE_3L_bidirectional") & (fs_df["feature_family"] == "full") & (fs_df["control"] == "none")].iloc[0]

    rhos = [1, 2, 5, 10]
    rf_lb = [rf_fs[f"prec_lb_{c}_mean"] for c, _ in caps]
    rf_ub = [rf_fs[f"prec_ub_{c}_mean"] for c, _ in caps]
    rf_lab_p = [rf_lab[f"precision_at_{c}_mean"] for c, _ in caps]
    gs_lb = [gs_fs[f"prec_lb_{c}_mean"] for c, _ in caps]

    ax2.fill_between(rhos, rf_lb, rf_ub, color="#2e86c1", alpha=0.20, label="RF Manski Interval [LB, UB]")
    ax2.plot(rhos, rf_lb, marker="o", color="#1b4f72", lw=1.5, label="RF Prec. LB (All Unk = Licit)")
    ax2.plot(rhos, rf_ub, marker="^", color="#1b4f72", lw=1.2, ls="--", label="RF Prec. UB (1 − Known Licit)")
    ax2.plot(rhos, rf_lab_p, marker="s", color="#c0392b", lw=1.6, ls="-.", label="RF Labeled-Only Prec. ($\\rho$ of 16,670)")
    ax2.plot(rhos, gs_lb, marker="d", color="#1e8449", lw=1.2, ls=":", label="GraphSAGE 3L (Full) Prec. LB")
    ax2.set_xticks(rhos)
    ax2.set_xticklabels(["1%", "2%", "5%", "10%"])
    ax2.set_xlabel("Full-Stream Review Budget ($\\rho$ of $67{,}504$ tx)")
    ax2.set_ylabel("Precision / Identification Bound")
    ax2.set_ylim(0.0, 1.07)
    ax2.set_title("(B) Partial Identification of Precision@$K$\nUnder 75.31% Unattributed Transactions", fontweight="bold")
    # Place legend cleanly below Panel B matching Panel A so zero curves are occluded
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=6.3, frameon=True, columnspacing=0.8)

    fig.tight_layout()
    _save(fig, "fig4_full_stream_partial_id")


def fig5_temporal_and_adaptive() -> None:
    """Two-panel temporal reliability & adaptive RF delay sensitivity figure (zero title/legend overlap)."""
    ts_df = pd.read_csv(V2_DIR / "per_timestep_diagnostics_v2.csv")
    adapt_df = pd.read_csv(V2_DIR / "adaptive_controls_per_seed.csv")
    m_df = pd.read_csv(V2_DIR / "master_results_v2.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.85), gridspec_kw={"width_ratios": [1.22, 1.0]})

    ax1.axvspan(42.5, 49.5, color="#fadbd8", alpha=0.45, zorder=0)
    styles = [
        ("RF_full", "RF (Full)", "#1b4f72", "-", "o", 1.7),
        ("HGB_full", "HistGBDT (Full)", "#1e8449", "-", "s", 1.5),
        ("MLP_full", "MLP (Full)", "#7d3c98", "--", "^", 1.2),
        ("GS_3L_bidir_full", "GraphSAGE 3L", "#d35400", ":", "d", 1.3),
        ("SlidingRF_d1", "Sliding RF (Δ=1)", "#2c3e50", "-.", "v", 1.5),
        ("ExpandingRF_d1", "Expanding RF (Δ=1)", "#16a085", "--", "P", 1.4),
    ]
    for cfg, lbl, col, ls, mk, lw in styles:
        sub = ts_df[ts_df["config"] == cfg].sort_values("timestep")
        if len(sub):
            ax1.plot(sub["timestep"], sub["ap"], label=lbl, color=col, linestyle=ls, marker=mk, markersize=3.4, linewidth=lw)
    ax1.axvline(42.5, color="#922b21", ls="--", lw=1.0)
    ax1.text(38.5, 0.08, "Pre-Shutdown\n(t=35–42)", ha="center", fontsize=7.0, color="#145a32", fontweight="bold")
    ax1.text(46.0, 0.93, "Post-Shutdown*\n(t=43–49)", ha="center", fontsize=7.0, color="#922b21", fontweight="bold")
    ax1.set_xticks(range(35, 50, 2))
    ax1.set_xlabel("Snapshot Timestep ($t$)")
    ax1.set_ylabel("Snapshot Average Precision (AP)")
    ax1.set_ylim(-0.02, 1.05)
    ax1.set_title("(A) Per-Timestep Ranking Reliability ($t=35$–$49$)", fontweight="bold", pad=38)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.20), ncol=3, fontsize=6.2, frameon=True, columnspacing=0.8)

    rf_stat = float(m_df[(m_df["model"] == "RandomForest") & (m_df["feature_family"] == "full") & (m_df["control"] == "base")]["ap_mean"].iloc[0])
    delays = [1, 2, 4]
    x = np.arange(len(delays))
    w = 0.24
    for idx, (var, lbl, col) in enumerate([
        ("SlidingWindowRF", "Sliding RF (Uncond.)", "#1b4f72"),
        ("ExpandingWindowRF", "Expanding RF (Uncond.)", "#16a085"),
        ("DDM_WarmStart_RF", "Warm-Start DDM RF", "#e67e22"),
    ]):
        means, errs = [], []
        for d in delays:
            sub = adapt_df[(adapt_df["variant"] == var) & (adapt_df["label_delay"] == d)]["ap"].to_numpy()
            means.append(float(sub.mean()))
            errs.append(float(sub.std(ddof=1) * 1.96 / np.sqrt(max(len(sub), 1))))
        bars = ax2.bar(x + (idx - 1) * w, means, width=w, color=col, alpha=0.88, label=lbl, yerr=errs, capsize=2.0, error_kw={"lw": 0.8})
        for bi, b in enumerate(bars):
            n_ret = adapt_df[(adapt_df["variant"] == var) & (adapt_df["label_delay"] == delays[bi])]["n_retrains"].mean()
            ret_lbl = f"{n_ret:.1f}r" if abs(n_ret - round(n_ret)) > 0.05 else f"{n_ret:.0f}r"
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.008, ret_lbl, ha="center", va="bottom", fontsize=6.3, color=col, fontweight="bold")

    ax2.axhline(rf_stat, color="#c0392b", ls="--", lw=1.2, label=f"Static RF = {rf_stat:.3f}")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Δ = 1 snap\n(2 wks)", "Δ = 2 snaps\n(4 wks)", "Δ = 4 snaps\n(8 wks)"], fontsize=7.4)
    ax2.set_ylabel("Pooled Average Precision (AP)")
    ax2.set_ylim(0.70, 0.935)
    ax2.set_title("(B) Adaptive RF & Delay Sensitivity\n(Labels = mean retraining count)", fontweight="bold", pad=38)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.20), ncol=2, fontsize=6.2, frameon=True, columnspacing=0.8)

    fig.tight_layout()
    _save(fig, "fig5_temporal_and_adaptive")


def fig6_calibration_reliability() -> None:
    """Two-panel probability calibration & family-specific Platt scaling comparison."""
    cal_df = pd.read_csv(V2_DIR / "calibration_bins_v2.csv")
    m_df = pd.read_csv(V2_DIR / "master_results_v2.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.25))

    ax1.plot([0, 1], [0, 1], color="#7f8c8d", ls="--", lw=1.0, label="Perfect Calibration")
    palette = {
        "RF (Full)": ("#1b4f72", "o"),
        "HistGBDT (Full)": ("#1e8449", "s"),
        "LR (Full)": ("#d35400", "^"),
        "MLP (Full)": ("#7d3c98", "v"),
        "GraphSAGE 3L Bidir (Full)": ("#c0392b", "d"),
        "GraphSAGE 2L Dual (Local)": ("#2e86c1", "P"),
    }
    for lbl, (col, mk) in palette.items():
        sub = cal_df[(cal_df["model_label"] == lbl) & (cal_df["count"] >= 20)]
        if len(sub):
            ax1.plot(sub["mean_prob"], sub["observed_rate"], marker=mk, markersize=4.0, lw=1.35, color=col, label=lbl)
    ax1.set_xlabel("Mean Predicted Illicit Probability")
    ax1.set_ylabel("Observed Illicit Rate (Labeled Subset)")
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.02)
    ax1.set_title("(A) Reliability Curves ($t=35$–$49$)", fontweight="bold")
    ax1.legend(loc="upper left", fontsize=6.5, frameon=True, framealpha=0.95)

    models = [("LogisticRegression", "LR"), ("RandomForest", "RF"), ("HistGradientBoosting", "HistGBDT"), ("MLP", "MLP")]
    x = np.arange(len(models))
    w = 0.37
    raw_b, platt_b = [], []
    for mk, _ in models:
        r = m_df[(m_df["model"] == mk) & (m_df["feature_family"] == "full") & (m_df["control"] == "base")].iloc[0]
        raw_b.append(float(r["brier_mean"]))
        platt_b.append(float(r["brier_platt_mean"]))
    b1 = ax2.bar(x - w / 2 - 0.01, raw_b, width=w, color="#5dade2", label="Raw Brier Score")
    b2 = ax2.bar(x + w / 2 + 0.01, platt_b, width=w, color="#1b4f72", label="OOF Platt-Calibrated Brier")
    for bars in (b1, b2):
        for b in bars:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.004, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=6.4)
    ax2.set_xticks(x)
    ax2.set_xticklabels([m[1] for m in models])
    ax2.set_ylabel("Brier Score (Lower is Better)")
    ax2.set_ylim(0, max(raw_b + platt_b) * 1.20)
    ax2.set_title("(B) Raw vs. Training-OOF Platt Calibration (Full)", fontweight="bold")
    ax2.legend(loc="upper right", fontsize=7.0, frameon=True)

    fig.tight_layout()
    _save(fig, "fig6_calibration_reliability")


def fig_leakage_sensitivity_v2() -> None:
    """Two-panel feature-availability & leakage sensitivity figure (Safar et al., 2026 taxonomy)."""
    meta = json.loads((LEAK_DIR / "leakage_sensitivity_meta.json").read_text())
    ls_df = pd.read_csv(LEAK_DIR / "leakage_sensitivity_summary.csv")
    m_df = pd.read_csv(V2_DIR / "master_results_v2.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.65), gridspec_kw={"width_ratios": [1.02, 1.18]})

    # Panel A: Feature count share vs descriptive RF (full, t<=34) Gini importance share
    fams = [
        ("addr_leaked_72", "Block-575,059\nAddr (72)", "#c0392b"),
        ("fwd_leaked_30", "Future Out-Tx\nAgg (30)", "#e67e22"),
        ("tx_only_18", "Hist.-Avail.\nTx (18)", "#1e8449"),
        ("in_tx_30", "Hist.-Avail.\nIn-Tx (30)", "#16a085"),
        ("unidentified_15", "Unidentified\n(15)", "#7f8c8d"),
    ]
    counts = meta["partition_counts"]
    ginis = meta["train_rf_full_gini_importance_by_family"]
    y = np.arange(len(fams))[::-1]
    h = 0.35

    col_shares = [counts[k] / 165.0 * 100.0 for k, _, _ in fams]
    gini_shares = [ginis[k] * 100.0 for k, _, _ in fams]
    colors = [c for _, _, c in fams]

    ax1.barh(y + h / 2, col_shares, height=h, color="#bdc3c7", edgecolor="white", label="% of 165 Columns")
    ax1.barh(y - h / 2, gini_shares, height=h, color=colors, alpha=0.90, edgecolor="white", label="RF Gini Share (colored by class)")
    for yi, cs, gs, col in zip(y, col_shares, gini_shares, colors):
        ax1.text(cs + 1.1, yi + h / 2, f"{cs:.1f}%", va="center", ha="left", fontsize=6.6, color="#566573")
        ax1.text(gs + 1.1, yi - h / 2, f"{gs:.1f}%", va="center", ha="left", fontsize=6.9, fontweight="bold", color=col)

    ax1.axhline(2.5, color="#922b21", ls=":", lw=0.9)
    ax1.text(77.5, 3.05, "Future-looking (102/165):\n61.8% cols | 77.6% Gini\n(descriptive split share)", ha="right", va="center",
             fontsize=6.2, color="#922b21", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#fdedec", edgecolor="#c0392b", lw=0.7))
    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl, _ in fams], fontsize=7.2)
    ax1.set_xlabel("Share of Columns / Descriptive RF Gini (%)")
    ax1.set_xlim(0, 79.5)
    ax1.set_title("(A) Feature Partition & Descriptive RF Gini\n(Šafář et al., 2026; model-dependent, $t \\leq 34$)", fontweight="bold", fontsize=8.5)
    ax1.legend(loc="lower right", fontsize=6.2, frameon=True, framealpha=0.95)
    ax1.grid(axis="y", visible=False)

    # Panel B: Out-of-time AP across released vs leakage-restricted feature configurations
    def _master(mod: str, fam: str):
        r = m_df[(m_df["model"] == mod) & (m_df["feature_family"] == fam) & (m_df["control"] == "base")].iloc[0]
        return float(r["ap_mean"]), max(0.0, float(r["ap_mean"] - r["ap_seed_ci_low"])), max(0.0, float(r["ap_seed_ci_high"] - r["ap_mean"]))

    def _leak(mod: str, sub: str):
        r = ls_df[(ls_df["model"] == mod) & (ls_df["subset"] == sub)].iloc[0]
        return float(r["ap_mean"]), max(0.0, float(r["ap_mean"] - r["ap_ci_lo"])), max(0.0, float(r["ap_ci_hi"] - r["ap_mean"]))

    configs = [
        ("Full\n(165)", "master", "full"),
        ("Local\n(93)", "master", "local"),
        ("Addr\n(72)", "leak", "addr_leaked_72"),
        ("Hist.\n(48)*", "leak", "causal_48"),
        ("No-Ht.\n(42)*", "leak", "causal_42_no_height"),
        ("Tx-Only\n(18)*", "leak", "tx_only_18"),
    ]
    xb = np.arange(len(configs))
    w = 0.36
    rf_vals, rf_lo, rf_hi, hgb_vals = [], [], [], []
    for _, src, key in configs:
        fn = _master if src == "master" else _leak
        rv, rlo, rhi = fn("RandomForest", key)
        hv, _, _ = fn("HistGradientBoosting", key)
        rf_vals.append(rv)
        rf_lo.append(rlo)
        rf_hi.append(rhi)
        hgb_vals.append(hv)

    ax2.bar(xb - w / 2, rf_vals, width=w, color="#1b4f72", alpha=0.90, label="RF (10-seed mean, 95% CI)",
            yerr=[rf_lo, rf_hi], capsize=1.8, error_kw={"lw": 0.8})
    ax2.bar(xb + w / 2, hgb_vals, width=w, color="#1e8449", alpha=0.90, hatch="//", edgecolor="white",
            label="HistGBDT (deterministic)")

    for i, (rv, hv) in enumerate(zip(rf_vals, hgb_vals)):
        ax2.text(xb[i] - w / 2 - 0.02, rv + rf_hi[i] + 0.008, f"{rv:.3f}", ha="center", va="bottom",
                 fontsize=5.8, color="#1b4f72", fontweight="bold", rotation=90)
        ax2.text(xb[i] + w / 2 + 0.02, hv + 0.008, f"{hv:.3f}", ha="center", va="bottom",
                 fontsize=5.8, color="#145a32", fontweight="bold", rotation=90)

    ax2.axvline(2.5, color="#7f8c8d", ls="--", lw=1.0)
    ax2.text(1.0, 0.905, "Released / Future-Looking", ha="center", fontsize=6.9, color="#922b21", fontweight="bold")
    ax2.text(4.0, 0.905, "Historically Available*", ha="center", fontsize=6.9, color="#145a32", fontweight="bold")
    ax2.set_xticks(xb)
    ax2.set_xticklabels([c[0] for c in configs], fontsize=7.0)
    ax2.set_ylabel("Out-of-Time Pooled AP ($t=35$–$49$)")
    ax2.set_ylim(0.35, 0.955)
    ax2.set_title("(B) Out-of-Time AP Sensitivity ($t=35$–$49$)\n(*confounded w/ dim. & addr loss; shared-addr persists)", fontweight="bold", fontsize=8.3)
    ax2.legend(loc="lower left", fontsize=6.3, frameon=True, framealpha=0.95)

    fig.tight_layout(w_pad=1.6)
    _save(fig, "fig_leakage_sensitivity_v2")


def main() -> None:
    fig1_info_availability_protocol()
    fig2_bowtie_and_macro_controls()
    fig_leakage_sensitivity_v2()
    fig3_graphsage_depth_direction()
    fig4_full_stream_partial_id()
    fig5_temporal_and_adaptive()
    fig6_calibration_reliability()
    print(f"All 7 polished v2 publication figures generated under {FIG_DIR}/.")


if __name__ == "__main__":
    main()
