# ATCT-D QRD 2027 (v2 Remediated) — Reproducibility Instructions

Use the [installation instructions](../../README.md#installation) first. This guide covers the main benchmark and feature sensitivity pipeline. The [additional retrospective runs](../../review/restricted-audit/) have separate instructions. Manuscript compilation requires the author source files.

---

## 1. Environment & Determinism Requirements

- **Verified Runtime Environment:**
  - Python `3.11.9` (`python3`)
  - `scikit-learn 1.7.1`, `torch 2.9.1`, `torch-geometric 2.8.0.post1`, `networkx 3.5`, `scipy 1.16.0`, `statsmodels`, `pandas`, `numpy`, `matplotlib`
  - Hardware tested: Apple Silicon M1 CPU (`device='cpu'`, `torch.set_num_threads(1)`, single-threaded BLAS/OpenMP via `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`).
- **Canonical Seeds (`configs/qrd2027.yaml`):** `[7, 19, 31, 43, 59, 71, 83, 97, 109, 127]`.
- **Dataset Placement:** Place canonical Elliptic CSV files (`elliptic_txs_features.csv`, `elliptic_txs_edgelist.csv`, `elliptic_txs_classes.csv`) in `data/raw/elliptic/`. Every script verifies canonical counts (`203,769` nodes, `234,355` edges, `46,564` labeled, `4,545` illicit, `42,019` licit, `157,205` unknown) and enforces `assert_no_temporal_leakage()` at $\tau = 34$.

---

## 2. Automated Verification Gate (Unit & Regression Tests)

```bash
python3 -m pytest -q
```
Expected: **61/61 passed** (0 failures), covering exact 5-way SCC partition, DAG vertex-relabeling invariance, bow-tie multi-anchor sensitivity, single-rule ADF-gated Granger screening, exact directed double-edge-swap rewiring, full-stream Manski partial-identification bounds (including zero-illicit snapshot `NaN` handling), non-circular block bootstrap, unpaired inference, `HistGradientBoostingBaseline`, `BinaryGraphSAGE` depth/direction parity against PyG `SAGEConv`, delayed-label adaptive RF controls, the 165-feature Šafář et al. (2026) mapping partition, and positive-affine global z-score cancellation.

---

## 3. End-to-End QRD 2027 v2 Pipeline (Ordered Stages)

All scripts write exclusively to `results/qrd2027_v2/`, `figures/qrd2027_v2/`, and `research-paper/tables_qrd2027_v2/`. Stages 3 and 4 checkpoint incrementally per seed/run and resume automatically if interrupted.

### Stage 1 — Structural DAG Audit, Bow-Tie Anchor Sensitivity & Exploratory Granger Screening (~20 s)
```bash
python3 scripts/qrd2027/run_v2_topology_and_granger.py
```
Outputs: `snapshot_structural_audit.csv`, `bowtie_anchor_sensitivity.csv`, `dag_invariants_by_timestep.csv`, `dag_topology_cache.npz`, `granger_dag_invariants_full.csv`, `granger_dag_invariants_sensitivity.csv`, `granger_legacy55_full.csv`, `topology_v2_summary.json`.

### Stage 2 — Training-Period ($t \le 34$) Rolling-Origin Validation & GraphSAGE Fold-4 Check (~14.2 min measured)
```bash
python3 scripts/qrd2027/run_v2_rolling_validation.py
```
Outputs: `rolling_validation_v2.csv`, `frozen_hyperparams_v2.json` (model-specific AND feature-family-specific hyperparameters, OOF thresholds, and Platt calibration parameters), `graphsage_fold4_validation.json`.

### Stage 3 — 10-Seed Tabular Matrix (LR, RF, HistGBDT, MLP), Macro Controls, Adaptive Controls ($\Delta \in \{1,2,4\}$) & Full-Stream Queue Audit (~108.9 min measured, 4 workers)
```bash
python3 scripts/qrd2027/run_v2_tabular_and_adaptive.py --workers 4
```
Outputs: `tabular_per_seed.csv`, `tabular_per_timestep.csv`, `topology_controls_per_seed.csv`, `adaptive_controls_per_seed.csv`, `adaptive_controls_per_timestep.csv`, `full_stream_tabular_per_seed.csv`, `full_stream_tabular_per_timestep.csv`, `tabular_mean_probs.npz`.

### Stage 4 — 10-Seed Depth- & Direction-Controlled GraphSAGE Audit with Full-Stream Queue Evaluation (~64.3 min measured, 4 workers, checkpointed)
```bash
python3 scripts/qrd2027/run_v2_graphsage_audit.py --workers 4 --epochs 120 --hidden 128
```
Outputs: `graphsage_v2_per_seed.csv`, `graphsage_v2_per_timestep.csv`, `full_stream_graphsage_per_seed.csv`, `full_stream_graphsage_per_timestep.csv`, `graphsage_probs/*.npy`.  
*(Note: Stage 5 also cross-checks bit-for-bit parity against preserved v1 3-layer bidirectional runs in `results/qrd2027/graphsage_per_seed.csv` and retains v1's 3-layer `edge_shuffle`/`degree_preserving` rows.)*

### Stage 5 — Statistical Validation, Effect Sizes, Non-Circular MBB & Multiplicity Control (~15 s)
```bash
python3 scripts/qrd2027/run_v2_statistical_analysis.py
```
Outputs: `master_results_v2.csv`, `full_stream_summary_v2.csv`, `statistical_tests_v2.json`, `per_timestep_diagnostics_v2.csv`, `calibration_bins_v2.csv`.

### Stage 5b — Companion Leakage-Restricted Feature Sensitivity Audit (~10 min measured, 4 workers)
```bash
python3 scripts/qrd2027/run_v2_leakage_sensitivity.py
```
Config: `configs/qrd2027_leakage_sensitivity.yaml`. Outputs under `results/qrd2027_v2_leakage_sensitivity/`: `elliptic_165_feature_mapping.csv`, `leakage_sensitivity_per_seed.csv`, `leakage_sensitivity_full_stream_per_seed.csv`, `leakage_sensitivity_summary.csv`, `leakage_sensitivity_meta.json`.

### Stage 6 — Publication Figures, Programmatic LaTeX Tables & Manuscript Compilation (~20 s)
```bash
python3 scripts/qrd2027/make_v2_figures.py
python3 scripts/qrd2027/export_v2_latex_tables.py
```

The remaining commands require the separately supplied manuscript source.

```bash
python3 scripts/qrd2027/audit_manuscript_claims.py research-paper/Atct-qrd27.tex
cd research-paper && pdflatex -interaction=nonstopmode Atct-qrd27.tex && pdflatex -interaction=nonstopmode Atct-qrd27.tex
```

---

## 4. Artifact Versioning & Checkpoint Invalidation Policy

- `results/qrd2027/`, `figures/qrd2027/`, `research-paper/tables_qrd2027/` — Preserved QRD 2027 v1 outputs (prior to adversarial scientific validity audit).
- `results/qrd2027_v2/`, `figures/qrd2027_v2/`, `research-paper/tables_qrd2027_v2/` — Remediated QRD 2027 v2 outputs under `configs/qrd2027.yaml` (Protocol Version `2.0-remediated`).
- `results/qrd2027_v2_leakage_sensitivity/` — Isolated Šafář et al. (2026) feature-mapping and leakage-restricted sensitivity outputs under `configs/qrd2027_leakage_sensitivity.yaml`.
- Whenever any model hyperparameter, feature slice, or preprocessing scope changes, write to a new versioned output directory rather than resuming against stale checkpoints.
