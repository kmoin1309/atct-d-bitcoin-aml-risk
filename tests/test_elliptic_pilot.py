import json
from pathlib import Path

import pandas as pd
import pytest

from atct.adapters.elliptic import EllipticAdapter
from atct.pilot import run_pilot


def _write_standin(root: Path) -> None:
    rows, edges, labels = [], [], []
    for timestep in range(1, 13):
        nodes = [f"tx-{timestep}-{i}" for i in range(6)]
        for i, node in enumerate(nodes):
            rows.append([node, timestep, float(i), float(timestep), float(i % 2)])
            labels.append([node, "1" if i in {0, 3} else "2"])
            edges.append([node, nodes[(i + 1) % len(nodes)]])
    pd.DataFrame(rows).to_csv(root / "elliptic_txs_features.csv", header=False, index=False)
    pd.DataFrame(edges).to_csv(root / "elliptic_txs_edgelist.csv", header=False, index=False)
    pd.DataFrame(labels).to_csv(root / "elliptic_txs_classes.csv", header=False, index=False)


def test_pilot_standin_writes_all_baselines_and_ablations(tmp_path):
    data_dir, output_dir = tmp_path / "elliptic", tmp_path / "results"
    data_dir.mkdir()
    _write_standin(data_dir)
    config = {
        "dataset": {"data_dir": str(data_dir), "cutoff": 8, "verify_canonical_counts": False},
        "models": ["RawFeatureRandomForest", "GraphSAGEStrict", "AdaptiveRFDrift", "TopoAugmentedRF"],
        "models_config": {"trees": 5, "graphsage_max_iter": 5, "retrain_window": 10},
        "ablations": ["none", "edge_shuffle", "edge_removed"],
        "seeds": [3], "causal": {"p_value": 0.05, "max_lag": 1}, "bootstrap": {"draws": 20}, "sanity_gate": False, "output_dir": str(output_dir),
    }
    metrics, _, _ = run_pilot(config)
    assert set(metrics.model) == {"RawFeatureRandomForest", "GraphSAGEStrict", "AdaptiveRFDrift", "TopoAugmentedRF"}
    assert len(metrics) == 12
    assert (output_dir / "per_timestep.csv").exists()
    assert "plain_language" in json.loads((output_dir / "summary.json").read_text())


def test_adapter_rejects_unexpected_real_label_values(tmp_path):
    _write_standin(tmp_path)
    classes = pd.read_csv(tmp_path / "elliptic_txs_classes.csv", header=None)
    classes.loc[0, 1] = -1
    classes.to_csv(tmp_path / "elliptic_txs_classes.csv", header=False, index=False)
    with pytest.raises(ValueError, match="unexpected Elliptic class"):
        EllipticAdapter(tmp_path, cutoff=8, verify_canonical_counts=False).load()


def test_adapter_accepts_kaggle_style_headers_on_classes_and_edges(tmp_path):
    # Regression guard: the Kaggle edge release has a real `txId1` header; treating
    # it as data previously shifted the edge table and broke canonical row validation.
    _write_standin(tmp_path)
    classes = pd.read_csv(tmp_path / "elliptic_txs_classes.csv", header=None)
    classes.columns = ["txId", "class"]
    classes.to_csv(tmp_path / "elliptic_txs_classes.csv", index=False)
    edges = pd.read_csv(tmp_path / "elliptic_txs_edgelist.csv", header=None)
    edges.columns = ["txId1", "txId2"]
    edges.to_csv(tmp_path / "elliptic_txs_edgelist.csv", index=False)
    loaded = EllipticAdapter(tmp_path, cutoff=8, verify_canonical_counts=False).load()
    assert loaded.metadata["edge_rows"] == len(edges)
