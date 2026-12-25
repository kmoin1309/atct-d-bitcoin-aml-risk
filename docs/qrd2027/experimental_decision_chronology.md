# QRD 2027 experimental decision chronology

## Initial evaluation

In July and August 2026, the team evaluated the baseline models on snapshots 35–49. This period had therefore been examined before the QRD 2027 protocol was finalized.

## QRD 2027 v1

1. **Methodological Corrections Implemented:**
   - Replaced "fraud detection" framing with illicit Bitcoin transaction detection / AML risk screening.
   - Replaced dual-scale/min-lag Granger test with single-rule ADF-gated `granger_screen_strict()` at fixed lag $k=2$ with BH-FDR (`0/55` BH survivors, `7/55` unadjusted $p<0.05$).
   - Replaced 4-way bow-tie ratio with exact 5-way sum-to-1 `scc_reachability_decomposition()`.
   - Replaced 3-output `MagantiGraphSAGE` with 2-class `BinaryGraphSAGE(out_channels=2)` using `SparseMeanSAGEConv` (verified $<10^{-5}$ vs. PyG `SAGEConv`) and added `predict_proba` across all models.
   - Added exact directed double-edge-swap rewiring (`degree_preserving_rewire_audited`) alongside destination-permuted `edge_shuffle` and `edge_removed`.
   - Verified 93 local + 72 aggregated feature split (`docs/dataset.md` corrected from `94+72=165`).
   - Added 4-fold expanding-window rolling validation strictly within $t=1\text{--}34$ (`results/qrd2027/rolling_validation.csv`, `frozen_hyperparams.json`, `graphsage_width_val.json` selecting `hidden=128` over `256`).
   - Added `LogisticRegression` and `MLP` baselines and macro-context controls (`+timestep`, `+7 unadj topo`, `+all 55 topo`, `+random context`).

2. **Disclosed Test-Set-Informed Debugging During QRD 2027 v1 (CRITICAL TRANSPARENCY DISCLOSURE):**
   - **Initial GraphSAGE `StandardScaler` Bug Discovery:** Initial runs of `scripts/qrd2027/run_graphsage_audit.py` on `t=35..49` (`local`, `none`, seeds 7 & 31, `epochs=200`) produced anomalously degraded scores (`AP = 0.30–0.46`, `F1 = 0.25`, `pred_pos_rate = 0.36–0.38`).
   - **Diagnostic Investigation on `split.test`:** Diagnostic runs directly inspected `split.test` (`t=35..49`) to trace the failure to fitting `StandardScaler` strictly on the `29,894` labeled training nodes rather than all `136,265` training-snapshot nodes (`t <= 34`). Features with tiny labeled variance inflated unlabeled node features up to `13,257 sigma`, destabilizing `BatchNorm1d` running statistics.
   - **Resulting Code & Config Changes:** `src/atct/baselines.py` (`GraphSAGEBinaryStrict.fit`) was modified to fit `StandardScaler` on all `t <= 34` training-snapshot nodes (reducing maximum unlabeled standardized magnitude from `13,257 sigma` to `303.9 sigma`), and `configs/qrd2027.yaml` was reduced from `epochs: 200` to `epochs: 120` after observing convergence on the 120-epoch diagnostic check (`AP = 0.6690` local, `0.6766` full on `t=35..49`).
   - **Consequence:** Although `StandardScaler` itself never accessed test-set (`t >= 35`) data, the decision to change scaler scope and epoch budget was informed by inspecting `t=35..49` outputs. Therefore, QRD 2027 v1's evaluation on `t=35..49` was **not** a single-pass untouched held-out test, and v1 artifacts are preserved untouched under `results/qrd2027/` for auditability.

---

## QRD 2027 methods audit

The audit examined test-period exposure, graph descriptor stability, calibration, label delays and inference. The following changes address these issues while retaining the disclosure of prior evaluation.

## Frozen QRD 2027 v2 Complete Scientific Remediation (`configs/qrd2027.yaml` v2.0, `results/qrd2027_v2/`)

Frozen **prior** to running any v2 test-period (`t=35..49`) evaluations:
1. **Protocol Honesty & Pre-Cutoff Checks:**
   - Removed `"pre-registered"` and `"evaluating once on t=35..49"` everywhere.
   - Described $t=35\text{--}49$ explicitly as a **previously examined chronological evaluation period**; noted that no independent external Elliptic-compatible labeled transaction dataset is available in this study, and explicitly stated that retrospective training-period validation (`t <= 34`) verifies internal technical soundness without erasing prior exposure to $t=35\text{--}49$.
   - Added Fold-4 (`t=1..30 -> 31..34`) pre-cutoff verification of `GraphSAGE` `all_train_nodes` vs. `labeled_only` scaler, `120` vs. `200` epochs, and depth/direction architecture configurations.
2. **Mathematical & Topological Validity:**
   - Added empirical multi-anchor sensitivity proof for bow-tie descriptors (`lex_max`, `lex_min`, `max_out_degree`, `max_in_degree`).
   - Added 14 strictly permutation-invariant DAG descriptors (`dag_invariant_features`), explicitly designated **exploratory**, screened strictly on $t \le 34$.
3. **Full-Stream Risk Screening (`N = 67,504`):**
   - Extended evaluation across ALL 10 seeds to both labeled-only (`16,670`) and full-stream (`67,504`, including `50,834` `unknown` nodes) queues at $\rho \in \{1\%, 2\%, 5\%, 10\%\}$ and $\hat{p} \ge 0.50$, computing sharp assumption-free Manski partial-identification precision and recall bounds for both pooled retrospective and sequential per-window ranking.
4. **Stronger Baselines (Tier 2):**
   - Added `HistGradientBoostingClassifier` validated per feature family (`local`, `agg`, `full`) strictly on `t <= 34` rolling folds, plus all macro-context controls.
   - Added `1-layer` and `2-layer` `GraphSAGE` controls (`none`, `edge_removed`, `degree_preserving`) and directional message-passing controls (`backward` causal parent-only, `forward` child-only, `directed_dual` separate incoming/outgoing channels) on `local` features across 10 seeds.
5. **Adaptive Risk Modeling Controls:**
   - Compared `StaticRF`, unconditional `SlidingWindowRF`, unconditional `ExpandingWindowRF`, warm-started `DDM_WarmStart_RF`, and legacy `DDM_Uncalibrated_Legacy_RF` under identical preprocessing and label-adjudication delays $\Delta \in \{1, 2, 4\}$ snapshots across 10 seeds.
6. **Statistical Validation Hygiene:**
   - Per-(model, feature-family) OOF Platt scaling & threshold tuning strictly on $t \le 34$.
   - Non-circular moving-block bootstrap ($b=3$) + regime-stratified reporting ($t=35\text{--}42$ vs. retrospectively identified post-shutdown $t=43\text{--}49$).
   - Strictly justified paired (same stochastic generator/seed) vs. unpaired (cross-model-family) tests, zero pseudo-replicated $p$-values for deterministic estimators, operationally justified equivalence margin ($\epsilon=0.005$ with sensitivity $\epsilon \in \{0.005, 0.010, 0.020\}$), non-parametric 90% bootstrap TOST check, and explicit primary vs. exploratory hypothesis families with BH-FDR multiplicity control.

## Retrospective sensitivity checks

The [restricted-feature runs](../../review/restricted-audit/) use seed 7 and include overlapping evaluation windows. They are additional sensitivity analyses.
