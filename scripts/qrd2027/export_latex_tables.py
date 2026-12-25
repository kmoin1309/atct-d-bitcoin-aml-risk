"""Generate exact LaTeX table fragments from results/qrd2027/ CSVs to eliminate transcription errors."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RESULTS_DIR = Path("results/qrd2027")
OUT_DIR = Path("research-paper/tables_qrd2027")


def _esc(s: str) -> str:
    return str(s).replace("_", r"\_")


def export_granger_appendix() -> None:
    df = pd.read_csv(RESULTS_DIR / "granger_screening_full.csv")
    # Split into two side-by-side blocks or one compact longtable/tabular of all 55 descriptors
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{\textbf{Complete Pre-Registered Granger Screening Table Across All $m=55$ Snapshot Descriptors ($t=1\text{--}34$, Target: Illicit Prevalence, Fixed Lag $k=2$, Single ADF-Gated Rule).} Descriptors are ordered by raw SSR $F$-test $p$-value. Exactly $7$ descriptors satisfy unadjusted $p < 0.05$; $0$ survive Benjamini--Hochberg FDR control at $q \le 0.05$ ($\min q = 0.1114$). Twenty-two descriptors are identically constant across $t=1\text{--}34$ (21 empty spectral bins plus \texttt{disconnected\_ratio}=0) and receive $p=1.0$.}",
        r"\label{tab:granger_full}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l c r r r c c | l c r r r c c@{}}",
        r"\toprule",
        r"\textbf{Descriptor} & \textbf{Tr.} & \textbf{$F$} & \textbf{Raw $p$} & \textbf{BH $q$} & \textbf{$p<.05$} & \textbf{BH} & \textbf{Descriptor} & \textbf{Tr.} & \textbf{$F$} & \textbf{Raw $p$} & \textbf{BH $q$} & \textbf{$p<.05$} & \textbf{BH} \\",
        r"\midrule",
    ]
    n = len(df)
    half = (n + 1) // 2
    for i in range(half):
        def fmt_row(idx: int) -> str:
            if idx >= n:
                return r"& & & & & &"
            r = df.iloc[idx]
            f_str = f"{r['f_stat']:.2f}" if pd.notna(r["f_stat"]) else "--"
            p_str = f"{r['p_value']:.4f}"
            q_str = f"{r['q_value']:.4f}"
            tr = {"level": "Lvl", "diff": "Diff", "constant": "Const"}[str(r["transform"])]
            u_str = r"\textbf{Y}" if bool(r["selected_unadjusted"]) else "N"
            b_str = r"\textbf{Y}" if bool(r["selected_bh"]) else "N"
            return f"\\texttt{{{_esc(r['feature'])}}} & {tr} & {f_str} & {p_str} & {q_str} & {u_str} & {b_str}"

        lines.append(f"{fmt_row(i)} & {fmt_row(i + half)} \\\\")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ])
    (OUT_DIR / "tab_granger_full.tex").write_text("\n".join(lines) + "\n")


def export_bowtie_summary() -> None:
    df = pd.read_csv(RESULTS_DIR / "bowtie_summary.csv")
    # Compact descriptive summary across train (1-34), test (35-49), and all 49 snapshots
    lines = [
        r"\begin{table}[!t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{\textbf{Exact 5-Way SCC-Centered Reachability Decomposition Summary Across All 49 Elliptic Snapshots.} Every snapshot is a single weakly connected directed acyclic graph ($|\text{GSCC}|=1$, $|\text{DISCONNECTED}|=0$), so $\text{gscc\_ratio}=1/|V_t|$ and all five partition ratios sum identically to $1.0000$.}",
        r"\label{tab:bowtie_summary}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l r r r r r r r@{}}",
        r"\toprule",
        r"\textbf{Window} & \textbf{Mean $|V_t|$} & \textbf{Max $|\text{GSCC}|$} & \textbf{Mean GSCC} & \textbf{Mean IN} & \textbf{Mean OUT} & \textbf{Mean Tendril} & \textbf{Mean Disc.} \\",
        r"\midrule",
    ]
    for label, sub in (
        ("Train ($t=1\\text{--}34$)", df[df["split"] == "train"]),
        ("Test ($t=35\\text{--}49$)", df[df["split"] == "test"]),
        ("All ($t=1\\text{--}49$)", df),
    ):
        lines.append(
            f"{label} & {sub['n_nodes'].mean():.1f} & {int(sub['gscc_count'].max())} & "
            f"{sub['gscc_ratio'].mean():.4f} & {sub['in_ratio'].mean():.4f} & {sub['out_ratio'].mean():.4f} & "
            f"{sub['tendril_ratio'].mean():.4f} & {sub['disconnected_ratio'].mean():.4f} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ])
    (OUT_DIR / "tab_bowtie_summary.tex").write_text("\n".join(lines) + "\n")


def export_per_timestep_table() -> None:
    df = pd.read_csv(RESULTS_DIR / "per_timestep_diagnostics.csv")
    rf = df[df["config"] == "RandomForest_full"].sort_values("timestep")
    gs = df[df["config"] == "GraphSAGEBinaryStrict_full"].sort_values("timestep")
    ddm = df[df["config"] == "AdaptiveRFDrift_DDM_full"].sort_values("timestep")

    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\scriptsize",
        r"\caption{\textbf{Per-Timestep Held-Out Diagnostics ($t=35\text{--}49$, 10-Seed Means).} Static \texttt{RF (Full)} and \texttt{GraphSAGE (Full, Real)} degrade sharply across $t=43\text{--}49$ even after positive support rebounds at $t=48$ ($n^+=36$) and $t=49$ ($n^+=56$). Under 1-period delayed-label online feedback, prequential \texttt{DDM} (triggering on all $15/15$ windows) restores ranking (AP, R@5\%) across $t=43\text{--}49$ even while fixed-threshold recall at $0.50$ remains near zero. Note that per-window R@5\% is bounded above by $\min(1, 0.05/\pi_t)$.}",
        r"\label{tab:per_timestep}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}r r r r | r r r r | r r r | r r r@{}}",
        r"\toprule",
        r" & & & & \multicolumn{4}{c|}{\textbf{Static RF (Full)}} & \multicolumn{3}{c|}{\textbf{GraphSAGE (Full, Real)}} & \multicolumn{3}{c}{\textbf{DDM (Prequential$^\dagger$)}} \\",
        r"\textbf{$t$} & \textbf{$n_t$} & \textbf{$n_t^+$} & \textbf{Prev.} & \textbf{AP} & \textbf{R@5\%} & \textbf{Rec.} & \textbf{Brier} & \textbf{AP} & \textbf{R@5\%} & \textbf{Brier} & \textbf{AP} & \textbf{R@5\%} & \textbf{Rec.} \\",
        r"\midrule",
    ]
    for (_, r), (_, g), (_, d) in zip(rf.iterrows(), gs.iterrows(), ddm.iterrows()):
        t = int(r["timestep"])
        if t == 43:
            lines.append(r"\midrule")
        lines.append(
            f"{t} & {int(r['n_labeled'])} & {int(r['n_illicit'])} & {r['prevalence']*100:.1f}\\% & "
            f"{r['ap']:.3f} & {r['recall_at_5pct']:.3f} & {r['recall']:.3f} & {r['brier']:.3f} & "
            f"{g['ap']:.3f} & {g['recall_at_5pct']:.3f} & {g['brier']:.3f} & "
            f"{d['ap']:.3f} & {d['recall_at_5pct']:.3f} & {d['recall']:.3f} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ])
    (OUT_DIR / "tab_per_timestep.tex").write_text("\n".join(lines) + "\n")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    export_granger_appendix()
    export_bowtie_summary()
    export_per_timestep_table()
    print(f"Exported LaTeX table fragments to {OUT_DIR}/")


if __name__ == "__main__":
    main()
