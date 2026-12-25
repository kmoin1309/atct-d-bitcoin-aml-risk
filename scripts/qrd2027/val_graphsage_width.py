"""Validate BinaryGraphSAGE hidden width (128 vs 256) strictly on rolling fold 4 (t=1..30 -> 31..34)."""

from __future__ import annotations

import concurrent.futures
import json
import time
from pathlib import Path

import numpy as np

from atct.adapters.elliptic import EllipticAdapter
from atct.baselines import GraphSAGEBinaryStrict, NodeBatch, select_feature_family
from atct.metrics import binary_risk_metrics
from atct.protocol import rolling_origin_splits


def eval_width(hidden: int) -> dict:
    import torch

    torch.set_num_threads(1)
    t0 = time.perf_counter()
    data = EllipticAdapter("data/raw/elliptic", cutoff=34, verify_canonical_counts=True).load()
    fold = rolling_origin_splits(data.snapshots, origins=((30, 34),))[0]

    def make_b(snaps):
        rows, s_nodes = [], set()
        for s in snaps:
            for nd in sorted(s.graph.nodes(), key=str):
                s_nodes.add(str(nd))
                if int(s.graph.nodes[nd].get("timestep", s.timestamp)) != s.timestamp:
                    continue
                lbl = data.labels.get(str(nd), np.nan)
                if not np.isnan(lbl):
                    rows.append((str(nd), int(s.timestamp), int(lbl)))
        nids = np.asarray([r[0] for r in rows])
        ts = np.asarray([r[1] for r in rows], dtype=int)
        y = np.asarray([r[2] for r in rows], dtype=int)
        raw = select_feature_family(data.raw_features.loc[nids].to_numpy(dtype=float), "full")
        ord_n = sorted(s_nodes)
        all_r = select_feature_family(data.raw_features.loc[ord_n].to_numpy(dtype=float), "full")
        lkp = {nid: all_r[i] for i, nid in enumerate(ord_n)}
        return NodeBatch(nids, ts, raw, np.zeros((len(rows), 0)), y, {int(s.timestamp): s.graph for s in snaps}), lkp

    tr_b, tr_l = make_b(fold.train)
    va_b, va_l = make_b(fold.test)
    m = GraphSAGEBinaryStrict(seed=7, epochs=200, hidden_channels=hidden)
    m.fit(tr_b, 30, all_node_raw_lookup=tr_l)
    p = m.predict_proba(va_b, all_node_raw_lookup=va_l)
    met = binary_risk_metrics(va_b.labels, p)
    return {
        "hidden": hidden,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "ap": round(met["ap"], 4),
        "roc_auc": round(met["roc_auc"], 4),
        "brier": round(met["brier"], 4),
        "f1": round(met["f1"], 4),
        "recall_at_5pct": round(met["recall_at_5pct"], 4),
    }


def main() -> None:
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
        out = list(pool.map(eval_width, [128, 256]))
    Path("results/qrd2027/graphsage_width_val.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
