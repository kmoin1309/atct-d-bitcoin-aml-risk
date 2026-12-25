"""QRD 2027 v2 Stage 1: DAG Structural Audit, Bow-Tie Anchor Sensitivity, and Exploratory Granger Screening.

Outputs under results/qrd2027_v2/:
  - snapshot_structural_audit.csv: DAG verification + intra-snapshot forward/backward edge prevalence
  - bowtie_anchor_sensitivity.csv: 49-snapshot 5-way reachability under 4 singleton anchor rules
  - dag_invariants_by_timestep.csv: 49-snapshot 14 strictly permutation-invariant DAG descriptors
  - dag_topology_cache.npz: cached 14 DAG invariants + legacy 55 descriptors for downstream controls
  - granger_dag_invariants_full.csv: exploratory single-rule ADF-gated Granger table (m=14, t<=34)
  - granger_dag_invariants_sensitivity.csv: lag k in {1,2,3} x target in {prevalence, count}
  - granger_legacy55_full.csv: audited legacy 55-descriptor table annotated with ID-dependence & testability
  - topology_v2_summary.json: comprehensive numerical summary for manuscript traceability
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats

from atct.adapters.elliptic import EllipticAdapter
from atct.causal import granger_screen_strict
from atct.protocol import assert_no_temporal_leakage, chronological_split
from atct.topology import (
    DAG_INVARIANT_FEATURE_NAMES,
    QRD_TOPOLOGY_FEATURE_NAMES,
    dag_invariant_features,
    qrd_topology_features,
    scc_anchor_sensitivity,
)

OUTPUT_DIR = Path("results/qrd2027_v2")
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

    # Verify zero cross-timestep edges directly in raw edgelist
    raw_edges = pd.read_csv("data/raw/elliptic/elliptic_txs_edgelist.csv")
    raw_feats = pd.read_csv("data/raw/elliptic/elliptic_txs_features.csv", header=None, usecols=[0, 1])
    raw_feats.columns = ["txId", "timestep"]
    tx_to_t = dict(zip(raw_feats["txId"].astype(str), raw_feats["timestep"].astype(int)))
    t_src = raw_edges["txId1"].astype(str).map(tx_to_t)
    t_dst = raw_edges["txId2"].astype(str).map(tx_to_t)
    n_same_t_edges = int((t_src == t_dst).sum())
    n_cross_t_edges = int((t_src != t_dst).sum())

    struct_rows = []
    anchor_rows = []
    dag_rows = []
    dag_mat = []
    legacy55_mat = []
    timesteps = []
    prevalences = []
    illicit_counts = []

    max_relabel_diff_dag = 0.0
    max_relabel_diff_bowtie = 0.0
    rng = np.random.default_rng(42)

    total_nodes_all = 0
    total_with_out = 0
    total_with_in = 0

    for snap in data.snapshots:
        t = int(snap.timestamp)
        g = snap.graph
        n_nodes = g.number_of_nodes()
        n_edges = g.number_of_edges()
        is_dag = bool(nx.is_directed_acyclic_graph(g))
        sccs = list(nx.strongly_connected_components(g))
        max_scc = max((len(c) for c in sccs), default=0)
        n_nontrivial_sccs = sum(1 for c in sccs if len(c) >= 2)

        n_with_out = sum(1 for _, d in g.out_degree() if d >= 1)
        n_with_in = sum(1 for _, d in g.in_degree() if d >= 1)
        total_nodes_all += n_nodes
        total_with_out += n_with_out
        total_with_in += n_with_in

        current_nodes = [
            str(node)
            for node, attrs in g.nodes(data=True)
            if int(attrs.get("timestep", t)) == t
        ]
        lbl = data.labels.reindex(current_nodes)
        n_lab = int(lbl.notna().sum())
        n_unk = int(lbl.isna().sum())
        n_ill = int((lbl == 1).sum())
        n_lic = int((lbl == 0).sum())
        prev = float(n_ill / n_lab) if n_lab else 0.0

        # Permutation-invariance check via random vertex relabeling on every snapshot
        dag_vec = dag_invariant_features(g)
        leg_vec = qrd_topology_features(g)
        perm_ids = rng.permutation(n_nodes)
        node_list = sorted(g.nodes(), key=str)
        relabel_map = {node_list[i]: f"perm_{perm_ids[i]:06d}" for i in range(n_nodes)}
        g_perm = nx.relabel_nodes(g, relabel_map, copy=True)
        dag_vec_perm = dag_invariant_features(g_perm)
        max_relabel_diff_dag = max(max_relabel_diff_dag, float(np.max(np.abs(dag_vec - dag_vec_perm))))

        sens = scc_anchor_sensitivity(g)
        sens_perm = scc_anchor_sensitivity(g_perm)
        max_relabel_diff_bowtie = max(
            max_relabel_diff_bowtie,
            float(np.max(np.abs(sens["lex_max"] - sens_perm["lex_max"]))),
        )

        struct_rows.append({
            "timestep": t,
            "split": "train" if t <= CUTOFF else "test",
            "n_nodes": n_nodes,
            "n_edges": n_edges,
            "n_labeled": n_lab,
            "n_unknown": n_unk,
            "unknown_share": n_unk / float(n_nodes),
            "n_illicit": n_ill,
            "n_licit": n_lic,
            "labeled_prevalence": prev,
            "is_dag": is_dag,
            "max_scc_size": max_scc,
            "n_nontrivial_sccs": n_nontrivial_sccs,
            "n_nodes_with_outgoing_edge": n_with_out,
            "frac_nodes_with_outgoing_edge": n_with_out / float(n_nodes),
            "n_nodes_with_incoming_edge": n_with_in,
            "frac_nodes_with_incoming_edge": n_with_in / float(n_nodes),
        })

        a_row: dict[str, object] = {"timestep": t, "split": "train" if t <= CUTOFF else "test", "n_nodes": n_nodes}
        for rule, vec in sens.items():
            a_row[f"{rule}_gscc"] = float(vec[0])
            a_row[f"{rule}_in"] = float(vec[1])
            a_row[f"{rule}_out"] = float(vec[2])
            a_row[f"{rule}_tendril"] = float(vec[3])
            a_row[f"{rule}_disconnected"] = float(vec[4])
        anchor_rows.append(a_row)

        d_row: dict[str, object] = {"timestep": t, "split": "train" if t <= CUTOFF else "test"}
        for name, val in zip(DAG_INVARIANT_FEATURE_NAMES, dag_vec):
            d_row[name] = float(val)
        dag_rows.append(d_row)

        timesteps.append(t)
        prevalences.append(prev)
        illicit_counts.append(n_ill)
        dag_mat.append(dag_vec)
        legacy55_mat.append(leg_vec)

    struct_df = pd.DataFrame(struct_rows)
    anchor_df = pd.DataFrame(anchor_rows)
    dag_df = pd.DataFrame(dag_rows)

    struct_df.to_csv(OUTPUT_DIR / "snapshot_structural_audit.csv", index=False)
    anchor_df.to_csv(OUTPUT_DIR / "bowtie_anchor_sensitivity.csv", index=False)
    dag_df.to_csv(OUTPUT_DIR / "dag_invariants_by_timestep.csv", index=False)

    dag_arr = np.vstack(dag_mat)
    legacy55_arr = np.vstack(legacy55_mat)
    timesteps_arr = np.asarray(timesteps, dtype=int)
    np.savez_compressed(
        OUTPUT_DIR / "dag_topology_cache.npz",
        timesteps=timesteps_arr,
        dag_invariants=dag_arr,
        dag_feature_names=np.asarray(DAG_INVARIANT_FEATURE_NAMES),
        legacy55=legacy55_arr,
        legacy55_feature_names=np.asarray(QRD_TOPOLOGY_FEATURE_NAMES),
    )

    # Quantify anchor-rule instability across the 49 DAG snapshots
    anchor_comparisons = {}
    for other in ("lex_min", "max_out_degree", "max_in_degree"):
        comp = {}
        for role in ("in", "out", "tendril"):
            a = anchor_df[f"lex_max_{role}"].to_numpy(dtype=float)
            b = anchor_df[f"{other}_{role}"].to_numpy(dtype=float)
            diff = np.abs(a - b)
            t_max = int(anchor_df.loc[int(np.argmax(diff)), "timestep"])
            pearson_r = float(stats.pearsonr(a, b).statistic) if np.std(a) > 0 and np.std(b) > 0 else float("nan")
            spearman_r = float(stats.spearmanr(a, b).statistic) if np.std(a) > 0 and np.std(b) > 0 else float("nan")
            comp[role] = {
                "lex_max_mean": float(a.mean()),
                f"{other}_mean": float(b.mean()),
                "pearson_r": round(pearson_r, 4),
                "spearman_r": round(spearman_r, 4),
                "max_abs_swing": round(float(diff.max()), 4),
                "max_swing_timestep": t_max,
                "max_swing_lex_max_val": round(float(a[int(np.argmax(diff))]), 4),
                f"max_swing_{other}_val": round(float(b[int(np.argmax(diff))]), 4),
            }
        anchor_comparisons[f"lex_max_vs_{other}"] = comp

    # Strict training-prefix (t <= 34) Granger screening
    train_mask = timesteps_arr <= CUTOFF
    y_prev_tr = np.asarray(prevalences, dtype=float)[train_mask]
    y_cnt_tr = np.asarray(illicit_counts, dtype=float)[train_mask]

    # 1. Exploratory permutation-invariant DAG family (m=14)
    dag_primary = granger_screen_strict(
        dag_arr[train_mask], y_prev_tr, DAG_INVARIANT_FEATURE_NAMES, lag=2, alpha=0.05, adf_alpha=0.05
    )
    dag_g_df = pd.DataFrame(dag_primary.log)
    dag_g_df["testable"] = dag_g_df["transform"] != "constant"
    dag_g_df["rank_p"] = dag_g_df["p_value"].rank(method="min").astype(int)
    dag_g_df = dag_g_df.sort_values("p_value").reset_index(drop=True)
    dag_g_df.to_csv(OUTPUT_DIR / "granger_dag_invariants_full.csv", index=False)

    # Also compute BH-FDR over strictly testable (non-constant) DAG descriptors
    from statsmodels.stats.multitest import multipletests
    testable_mask = dag_g_df["testable"].to_numpy()
    q_testable = np.ones(len(dag_g_df), dtype=float)
    if testable_mask.any():
        _, q_sub, _, _ = multipletests(dag_g_df.loc[testable_mask, "p_value"].to_numpy(), alpha=0.05, method="fdr_bh")
        q_testable[testable_mask] = q_sub
    dag_g_df["q_value_testable_only"] = q_testable
    dag_g_df.to_csv(OUTPUT_DIR / "granger_dag_invariants_full.csv", index=False)

    dag_sens_rows = []
    for target_name, y_vec in (("illicit_prevalence", y_prev_tr), ("illicit_count", y_cnt_tr)):
        for lag in (1, 2, 3):
            res = granger_screen_strict(
                dag_arr[train_mask], y_vec, DAG_INVARIANT_FEATURE_NAMES, lag=lag, alpha=0.05, adf_alpha=0.05
            )
            unadj = [r["feature"] for r in res.log if r["selected_unadjusted"]]
            bh = [r["feature"] for r in res.log if r["selected_bh"]]
            n_testable = sum(1 for r in res.log if r["transform"] != "constant")
            p_testable = [float(r["p_value"]) for r in res.log if r["transform"] != "constant"]
            min_q_testable = float(multipletests(p_testable, alpha=0.05, method="fdr_bh")[1].min()) if p_testable else 1.0
            dag_sens_rows.append({
                "target": target_name,
                "lag": lag,
                "n_total": len(res.log),
                "n_testable": n_testable,
                "n_unadjusted_p05": len(unadj),
                "n_bh_fdr_all_q05": len(bh),
                "min_p": float(min(r["p_value"] for r in res.log)),
                "min_q_all": float(min(r["q_value"] for r in res.log)),
                "min_q_testable": min_q_testable,
                "unadjusted_features": ";".join(unadj),
                "bh_features": ";".join(bh),
            })
    dag_sens_df = pd.DataFrame(dag_sens_rows)
    dag_sens_df.to_csv(OUTPUT_DIR / "granger_dag_invariants_sensitivity.csv", index=False)

    # 2. Audited legacy 55-descriptor table with explicit ID-dependence and testability flags
    leg_primary = granger_screen_strict(
        legacy55_arr[train_mask], y_prev_tr, QRD_TOPOLOGY_FEATURE_NAMES, lag=2, alpha=0.05, adf_alpha=0.05
    )
    leg_df = pd.DataFrame(leg_primary.log)
    leg_df["is_id_dependent_on_dag"] = leg_df["feature"].isin(["in_ratio", "out_ratio", "tendril_ratio"])
    leg_df["testable"] = leg_df["transform"] != "constant"
    leg_df["rank_p"] = leg_df["p_value"].rank(method="min").astype(int)
    leg_df = leg_df.sort_values("p_value").reset_index(drop=True)
    leg_df.to_csv(OUTPUT_DIR / "granger_legacy55_full.csv", index=False)

    summary = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "n_snapshots": len(timesteps),
        "all_49_snapshots_strict_dag": bool(struct_df["is_dag"].all()),
        "max_scc_size_all_49": int(struct_df["max_scc_size"].max()),
        "n_nontrivial_sccs_all_49": int(struct_df["n_nontrivial_sccs"].sum()),
        "raw_edges_same_timestep": n_same_t_edges,
        "raw_edges_cross_timestep": n_cross_t_edges,
        "total_nodes": total_nodes_all,
        "nodes_with_outgoing_edge": total_with_out,
        "frac_nodes_with_outgoing_edge": round(total_with_out / float(total_nodes_all), 6),
        "nodes_with_incoming_edge": total_with_in,
        "frac_nodes_with_incoming_edge": round(total_with_in / float(total_nodes_all), 6),
        "relabeling_max_abs_diff_dag_invariants": max_relabel_diff_dag,
        "relabeling_max_abs_diff_bowtie_lex_max": round(max_relabel_diff_bowtie, 6),
        "anchor_comparisons": anchor_comparisons,
        "dag_invariants_summary": {
            "n_descriptors": len(DAG_INVARIANT_FEATURE_NAMES),
            "n_testable_train": int(dag_g_df["testable"].sum()),
            "n_constant_train": int((~dag_g_df["testable"]).sum()),
            "primary_lag2_n_unadjusted": int(dag_g_df["selected_unadjusted"].sum()),
            "primary_lag2_n_bh_all14": int(dag_g_df["selected_bh"].sum()),
            "primary_lag2_n_bh_testable": int((dag_g_df["q_value_testable_only"] < 0.05).sum()),
            "primary_lag2_min_p": round(float(dag_g_df["p_value"].min()), 6),
            "primary_lag2_min_q_all14": round(float(dag_g_df["q_value"].min()), 6),
            "primary_lag2_min_q_testable": round(float(dag_g_df["q_value_testable_only"].min()), 6),
            "primary_lag2_unadjusted_features": dag_g_df.loc[dag_g_df["selected_unadjusted"], "feature"].tolist(),
        },
        "legacy55_summary": {
            "n_descriptors": 55,
            "n_id_dependent_on_dag": int(leg_df["is_id_dependent_on_dag"].sum()),
            "n_testable_train": int(leg_df["testable"].sum()),
            "primary_lag2_n_unadjusted": int(leg_df["selected_unadjusted"].sum()),
            "primary_lag2_n_bh": int(leg_df["selected_bh"].sum()),
        },
    }
    (OUTPUT_DIR / "topology_v2_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print("\nExploratory DAG Invariants Granger Table (lag=2, prevalence, t<=34):")
    print(dag_g_df[["feature", "adf_p", "transform", "f_stat", "p_value", "q_value", "q_value_testable_only"]].to_string(index=False))
    print("\nExploratory DAG Sensitivity Table:")
    print(dag_sens_df[["target", "lag", "n_testable", "n_unadjusted_p05", "n_bh_fdr_all_q05", "min_p", "min_q_all", "min_q_testable"]].to_string(index=False))


if __name__ == "__main__":
    main()
