# ATCT-D · Bitcoin transaction screening

**How many known illicit transactions can investigators find when they can review only 5% of the stream?** ATCT-D studies how that answer changes with the review schedule, the information available to a model and the delay before labels arrive.

This repository accompanies the QRD 2027 manuscript *Auditing Temporal Model Risk, Graph Information, and Incomplete Ground Truth in Bitcoin Illicit Transaction Screening*.

## Review the evidence

The archived results can be inspected directly on GitHub without downloading the dataset.

| Research question | Evidence |
| --- | --- |
| How sensitive is bow-tie structure to the choice of anchor? | [Anchor comparisons](results/qrd2027_v2/bowtie_anchor_sensitivity.csv) · [Snapshot diagnostics](results/qrd2027_v2/snapshot_structural_audit.csv) |
| How much do graph edges and feature availability matter? | [GraphSAGE runs](results/qrd2027_v2/graphsage_v2_per_seed.csv) · [Restricted features](results/qrd2027_v2_leakage_sensitivity/) |
| How does performance change over time? | [Adaptive models](results/qrd2027_v2/adaptive_controls_per_timestep.csv) · [Calibration](results/qrd2027_v2/calibration_bins_v2.csv) |
| What can incomplete labels tell us about a review queue? | [Full-stream estimates](results/qrd2027_v2/full_stream_summary_v2.csv) · [Bounds](figures/qrd2027_v2/fig4_full_stream_partial_id.pdf) |

[Study protocol](configs/qrd2027.yaml) · [Decision history](docs/qrd2027/experimental_decision_chronology.md) · [Statistical tests](results/qrd2027_v2/statistical_tests_v2.json) · [All figures](figures/qrd2027_v2/)

## Interpreting the results

The evaluation covers 67,504 transactions in snapshots 35–49. About 75% have unknown labels. Recall therefore measures coverage of **known** illicit transactions. The paper reports bounds for quantities that depend on the missing labels. A single pooled queue allows capacity to shift between snapshots. A separate queue in each snapshot constrains when investigators can act.

![How feature availability and chronological validation relate to the evaluation period](figures/qrd2027_v2/fig1_info_availability_protocol.png)

The team had previously examined the evaluation period. Some released Elliptic features use future information, so the 165- and 93-feature benchmarks cannot establish performance at transaction time. The study uses one dataset.

### Additional sensitivity checks

The [review supplement](review/restricted-audit/) includes the scripts and archived outputs for 16 configurations and eight evaluations at different training cutoffs. These retrospective checks use **seed 7 only**. The main benchmark uses ten seeds.

| Feature set | Sliding-window RF | Expanding-window RF |
| --- | ---: | ---: |
| 18 features | 0.7004 | 0.6448 |
| 48 features | 0.7608 | 0.7840 |

Values are pooled average precision on labeled transactions. The ordering changes with the feature set, so this comparison does not establish a generally preferable retraining schedule.

## Installation

Use Python 3.11.9 for the study environment. The manuscript and raw transaction files are excluded from this repository.

```bash
git clone https://github.com/kmoin1309/atct-d-bitcoin-aml-risk.git
cd atct-d-bitcoin-aml-risk
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[gnn,viz,dev]"
python -m pytest
```

## Reproduction

1. Follow the [dataset guide](docs/dataset.md) to obtain the Elliptic files separately and check their hashes.
2. Use the [reproduction guide](docs/qrd2027/reproducibility_instructions.md) for the environment, run order and checkpoint handling. Use a fresh clone for reruns because scripts can update archived outputs.
3. Run the [additional checks](review/restricted-audit/README.md) separately. The instructions preserve the archived JSON files.

## Authors & License

- **Authors:** Muhammad Moinuddin Quazi, Shruti Parange — Department of Computer Engineering, Terna Engineering College, University of Mumbai, India.
- **Code License:** [Apache License 2.0](LICENSE).
- **Dataset License:** Elliptic Bitcoin Transaction Dataset under [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).
