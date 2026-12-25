"""Run from repository root with PYTHONPATH=src:scripts/qrd2027."""

from pathlib import Path
import sys
import json
import run_v2_graphsage_audit as graph
import run_v2_leakage_sensitivity as audit
import numpy as np
import torch
from atct.baselines import SlidingWindowRF, ExpandingWindowRF, WarmStartDDMRF
from sklearn.metrics import average_precision_score

torch.set_num_threads(1)
mode = sys.argv[1]
width = int(sys.argv[2])
columns = audit.SUBSETS[{18: "tx_only_18", 48: "causal_48"}[width]]
audit._init_worker()
data = audit._W_DATA
split = graph.chronological_split(data.snapshots, 34)


def batch(snapshots, all_nodes=False):
    return audit._make_batch(data, snapshots, columns, include_unknown=all_nodes)


train = batch(split.train)
test = batch(split.test)
stream = batch(split.test, True)
known = stream.labels >= 0
assert len(stream.labels) == 67504 and np.array_equal(
    stream.node_ids[known], test.node_ids
)
times = np.unique(stream.timestamps)
groups = [np.flatnonzero(stream.timestamps == t) for t in times]
raw = {int(t): stream.raw[idx] for t, idx in zip(times, groups)}


def report(name, scores, **details):
    assert np.isfinite(scores).all()
    hits = []
    counts = []
    for idx in groups:
        queue = idx[np.argsort(-scores[idx], kind="stable")[: len(idx) // 20]]
        hits.append(sum(stream.labels[queue] == 1))
        counts.append(sum(stream.labels[idx] == 1))
    result = dict(
        width=width,
        model=name,
        ap=average_precision_score(test.labels, scores[known]),
        macro=float(np.mean(np.divide(hits, counts))),
        weighted=float(sum(hits) / sum(counts)),
        **details,
    )
    print(result, flush=True)
    Path(__file__).with_name(f"{width}_{name}.json").write_text(
        json.dumps(result, indent=2)
    )


if mode == "graph":
    all_train = batch(split.train, True)
    lookup = dict(zip(all_train.node_ids, all_train.raw))
    test_lookup = dict(zip(stream.node_ids, stream.raw))
    for depth, direction in [
        (1, "bidirectional"),
        (2, "backward"),
        (2, "bidirectional"),
        (3, "bidirectional"),
    ]:
        model = graph.GraphSAGEBinaryStrict(
            seed=7,
            epochs=120,
            hidden_channels=128,
            num_layers=depth,
            direction=direction,
            scaler_scope="all_train_nodes",
        )
        model.fit(train, 34, all_node_raw_lookup=lookup)
        probs = model.predict_all_nodes_proba(
            test.graphs, all_node_raw_lookup=test_lookup
        )
        report(f"{depth}_{direction}", np.array([probs[n] for n in stream.node_ids]))
else:
    params = dict(trees=300, seed=7, min_samples_leaf=5)
    if mode == "expand":
        models = [ExpandingWindowRF(**params)]
    else:
        base = SlidingWindowRF(**params, retrain_window=5000).fit(train, 34)
        report("static", base.predict_proba_array(stream.raw))
        errors = []
        folds = []
        for end, last in audit.ORIGINS:
            fit = batch([s for s in split.train if s.timestamp <= end])
            val = batch([s for s in split.train if end < s.timestamp <= last])
            prob = base.fit(fit, end).predict_proba_array(val.raw)
            errors.extend((prob >= 0.5) != val.labels)
            folds.append(float(average_precision_score(val.labels, prob)))
        print("folds", folds, "error", np.mean(errors))
        models = [
            base,
            WarmStartDDMRF(
                **params,
                retrain_window=5000,
                baseline_error_rate=float(np.mean(errors)),
                baseline_n=200,
            ),
        ]
    for model in models:
        model.fit(train, 34)
        _, lab, full = model.predict_stream_proba(test, full_stream_raw_by_t=raw)
        scores = np.concatenate([full[t] for t in times])
        assert np.allclose(scores[known], lab)
        report(type(model).__name__, scores, retrains=len(model.retrain_events))
