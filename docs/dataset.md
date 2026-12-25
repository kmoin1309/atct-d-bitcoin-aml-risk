# ATCT-D Dataset Specification & Manifest

**Dataset:** Elliptic Bitcoin Transaction Dataset  
**License:** CC BY-NC-ND 4.0 (Attribution-NonCommercial-NoDerivatives)  
**Primary Source:** [Kaggle Official Release](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set)  

---

## 1. Raw File Verification & SHA256 Checksums

| File | SHA256 Hash | Size (Bytes) | Header Status |
| :--- | :--- | :--- | :--- |
| `elliptic_txs_classes.csv` | `93e2e7b2405c735ba752bf6ba06b947561deddd1f5a8fc91e46f6a4c0e439493` | 3,305,144 | `txId,class` |
| `elliptic_txs_edgelist.csv` | `a35053ba68a98e4382cae2ba65b9d9e36b23b6439e02dff084971b1b72a5156e` | 4,470,584 | `txId1,txId2` |
| `elliptic_txs_features.csv` | `fd7f83573443c9e302e371d3f110e3b6224160f5d1ed8a287757936127800ff0` | 689,683,771 | Headerless (0-indexed) |

---

## 2. Canonical Population Counts

- **Total Transactions (Nodes):** $203,769$
- **Total Transaction Linkages (Edges):** $234,355$
- **Total Timesteps:** $49$ (per Weber et al., 2019, each snapshot is a single connected component of transactions occurring within $<3$ hours of each other, with consecutive snapshots spaced $\approx 2$ weeks apart)
- **Raw Features per Node:** $165$ ($93$ local transaction attributes `raw_000`--`raw_092` + $72$ aggregated 1-hop neighborhood attributes `raw_093`--`raw_164`; excluding `txId` and `timestep`, where Weber et al. count `timestep` as the 94th local feature)
- **Total Labeled Nodes:** $46,564$ ($22.85\%$ of graph)
  - Illicit Class (`1`): $4,545$ transactions ($9.76\%$ of labeled nodes)
  - Licit Class (`2`): $42,019$ transactions ($90.24\%$ of labeled nodes)
- **Total Unlabeled Nodes (`unknown`):** $157,205$ ($77.15\%$ of graph)

---

## 3. Labeled Population Discrepancy (471 vs. 986 at Timestep 48)

A critical finding from our dataset audit is a population census discrepancy between the canonical Kaggle Elliptic release and external reported baselines (notably Maganti, 2026, Table 3):

| Source | Timestep | Total Labeled Nodes | Illicit Nodes ($y=1$) | Licit Nodes ($y=0$) | Illicit Base Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Canonical Kaggle Elliptic (This Work)** | $t=48$ | **471** | **36** | **435** | **7.64%** |
| **Maganti (2026, Table 3)** | $t=48$ | **986** | **36** | $\approx 950$ | $\approx 3.65\%$ |

### Audit & Provenance Analysis:
1. **Identical Illicit Count:** The illicit transaction count ($36$) matches exactly between both studies.
2. **Licit Population Mismatch:** The licit node count differs substantially ($435$ in canonical vs. $\approx 950$ reported).
3. **Unlabeled Census:** In canonical Kaggle, timestep 48 contains $2,483$ unlabeled (`unknown`) nodes ($84.06\%$ of the 2,954 nodes at $t=48$).
4. **Provenance Status:** **`UNKNOWN`**. Because external artifacts do not publish exact preprocessing or entity mappings, we explicitly categorize the cause of this difference as **UNKNOWN**. We do not attribute it to pseudo-labeling, entity aggregation, or dataset augmentation without direct provenance evidence.
5. **Research Implication:** Internal validity within ATCT-D is 100% sound because all models, screening configurations, and ablations are evaluated on the identical canonical data population. Cross-study comparisons against external reported figures are treated as directional observations rather than exact matched-population replications.

---

## 4. Label Handling & Invariants

1. **Ground-Truth Label Mapping:**
   - Class `1` $\rightarrow 1$ (Illicit minority class)
   - Class `2` $\rightarrow 0$ (Licit majority class)
   - Class `unknown` $\rightarrow \text{NaN}$ (Excluded from supervised loss and evaluation metrics; retained in adjacency graphs for message passing)
2. **Zero Transductive Pseudo-Labeling:**
   - Unlabeled transactions are never converted to licit.
   - Only ground truth labeled transactions ($y \in \{0, 1\}$) are evaluated in loss functions and test metric calculations.
3. **Deterministic Entity Sorting:**
   - All node IDs and edge tuples are lexicographically sorted prior to graph/tensor construction to guarantee bit-identical reproduction across platforms.
