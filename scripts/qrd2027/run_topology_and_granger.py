"""QRD 2027 Stage 1: Exact 5-way SCC-reachability decomposition + pre-registered Granger screening.

Outputs under results/qrd2027/:
  - bowtie_summary.csv: 49-snapshot SCC-centered reachability decomposition with sum-to-1 verification
  - granger_screening_full.csv: all 55 descriptors (ADF p, transform, lag=2, F, raw p, BH q, flags)
  - granger_sensitivity.csv: lag k in {1,2,3} x target in {illicit_prevalence, illicit_count}
  - topology_cache.npz: cached 49 x 55 snapshot topology matrix for downstream experiments
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from atct.adapters.elliptic import EllipticAdapter
from atct.causal import granger_screen_strict
from atct.protocol import assert_no_temporal_leakage, chronological_split
from atct.topology import (
    QRD_TOPOLOGY_FEATURE_NAMES,
    normalized_laplacian_density,
    scc_reachability_decomposition,
    scc_reachability_ratios,
)

OUTPUT_DIR = Path("results/qrd2027")
CUTOFF = 34


def main() -> None:
    t0 = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    adapter = EllipticAdapter("data/raw/elliptic", cutoff=CUTOFF, verify_canonical_counts=True)
    data = adapter.load()
    split = chronological_split(data.snapshots, CUTOFF)
    assert_no_temporal_leakage(
        split,
        normalisation_node_ids=[node for snap in split.train for node in snap.graph.nodes],
    )

    bowtie_rows = []
    topo_matrix = []
    timesteps = []
    prevalences = []
    illicit_counts = []
    labeled_counts = []

    for snap in data.snapshots:
        t = int(snap.timestamp)
        g = snap.graph
        n_nodes = g.number_of_nodes()
        n_edges = g.number_of_edges()

        parts = scc_reachability_decomposition(g)
        sets = [parts["gscc"], parts["in"], parts["out"], parts["tendril"], parts["disconnected"]]
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                assert not (sets[i] & sets[j]), f"t={t}: overlapping partition sets"
        assert sum(len(s) for s in sets) == n_nodes, f"t={t}: partition size mismatch"

        ratios = scc_reachability_ratios(g)
        assert np.isclose(ratios.sum(), 1.0), f"t={t}: ratios do not sum to 1"
        spec = normalized_laplacian_density(g, bins=50)
        topo_vec = np.concatenate((ratios, spec))

        current_nodes = [
            str(node)
            for node, attrs in g.nodes(data=True)
            if int(attrs.get("timestep", t)) == t
        ]
        lbl = data.labels.reindex(current_nodes).dropna()
        n_lab = int(len(lbl))
        n_ill = int((lbl == 1).sum())
        prev = float(n_ill / n_lab) if n_lab else 0.0

        timesteps.append(t)
        topo_matrix.append(topo_vec)
        prevalences.append(prev)
        illicit_counts.append(n_ill)
        labeled_counts.append(n_lab)

        bowtie_rows.append({
            "timestep": t,
            "split": "train" if t <= CUTOFF else "test",
            "n_nodes": n_nodes,
            "n_edges": n_edges,
            "n_labeled": n_lab,
            "n_illicit": n_ill,
            "illicit_prevalence": prev,
            "gscc_count": len(parts["gscc"]),
            "in_count": len(parts["in"]),
            "out_count": len(parts["out"]),
            "tendril_count": len(parts["tendril"]),
            "disconnected_count": len(parts["disconnected"]),
            "gscc_ratio": float(ratios[0]),
            "in_ratio": float(ratios[1]),
            "out_ratio": float(ratios[2]),
            "tendril_ratio": float(ratios[3]),
            "disconnected_ratio": float(ratios[4]),
            "ratio_sum": float(ratios.sum()),
        })

    bowtie_df = pd.DataFrame(bowtie_rows)
    bowtie_df.to_csv(OUTPUT_DIR / "bowtie_summary.csv", index=False)

    topo_arr = np.vstack(topo_matrix)
    timesteps_arr = np.asarray(timesteps, dtype=int)
    np.savez_compressed(
        OUTPUT_DIR / "topology_cache.npz",
        timesteps=timesteps_arr,
        topology=topo_arr,
        feature_names=np.asarray(QRD_TOPOLOGY_FEATURE_NAMES),
    )

    # Strict training-prefix screening (t <= 34 ONLY)
    train_mask = timesteps_arr <= CUTOFF
    x_train = topo_arr[train_mask]
    y_prev_train = np.asarray(prevalences, dtype=float)[train_mask]
    y_cnt_train = np.asarray(illicit_counts, dtype=float)[train_mask]

    primary = granger_screen_strict(
        x_train,
        y_prev_train,
        QRD_TOPOLOGY_FEATURE_NAMES,
        lag=2,
        alpha=0.05,
        adf_alpha=0.05,
    )
    full_df = pd.DataFrame(primary.log)
    full_df["rank_p"] = full_df["p_value"].rank(method="min").astype(int)
    full_df = full_df.sort_values("p_value").reset_index(drop=True)
    full_df.to_csv(OUTPUT_DIR / "granger_screening_full.csv", index=False)

    # Sensitivity across lag k in {1, 2, 3} and target in {illicit_prevalence, illicit_count}
    sens_rows = []
    for target_name, y_vec in (("illicit_prevalence", y_prev_train), ("illicit_count", y_cnt_train)):
        for lag in (1, 2, 3):
            res = granger_screen_strict(
                x_train, y_vec, QRD_TOPOLOGY_FEATURE_NAMES, lag=lag, alpha=0.05, adf_alpha=0.05
            )
            unadj = [r["feature"] for r in res.log if r["selected_unadjusted"]]
            bh = [r["feature"] for r in res.log if r["selected_bh"]]
            sens_rows.append({
                "target": target_name,
                "lag": lag,
                "n_tested": len(res.log),
                "n_unadjusted_p05": len(unadj),
                "n_bh_fdr_q05": len(bh),
                "unadjusted_features": ";".join(unadj),
                "bh_features": ";".join(bh),
                "min_p": float(min(r["p_value"] for r in res.log)),
                "min_q": float(min(r["q_value"] for r in res.log)),
            })
    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(OUTPUT_DIR / "granger_sensitivity.csv", index=False)

    summary = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "n_snapshots": len(timesteps),
        "n_train_snapshots": int(train_mask.sum()),
        "n_descriptors": len(QRD_TOPOLOGY_FEATURE_NAMES),
        "max_gscc_count_all_49": int(bowtie_df["gscc_count"].max()),
        "median_gscc_count_all_49": float(bowtie_df["gscc_count"].median()),
        "mean_disconnected_ratio_all_49": float(bowtie_df["disconnected_ratio"].mean()),
        "primary_target": "illicit_prevalence",
        "primary_lag": 2,
        "primary_n_unadjusted": int(full_df["selected_unadjusted"].sum()),
        "primary_n_bh": int(full_df["selected_bh"].sum()),
        "primary_unadjusted_features": full_df.loc[full_df["selected_unadjusted"], "feature"].tolist(),
        "primary_bh_features": full_df.loc[full_df["selected_bh"], "feature"].tolist(),
    }
    (OUTPUT_DIR / "topology_granger_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print("\nSensitivity summary:")
    print(sens_df[["target", "lag", "n_unadjusted_p05", "n_bh_fdr_q05", "min_p", "min_q"]].to_string(index=False))


if __name__ == "__main__":
    main()
