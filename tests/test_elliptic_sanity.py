from pathlib import Path

import pandas as pd

from atct.pilot import run_raw_sanity


def _write_standin(root: Path) -> None:
    rows, edges, labels = [], [], []
    for timestep in range(1, 13):
        nodes = [f"sanity-{timestep}-{i}" for i in range(6)]
        for i, node in enumerate(nodes):
            rows.append([node, timestep, float(i), float(timestep), float(i % 2)])
            labels.append([node, "1" if i in {0, 3} else "2"])
            edges.append([node, nodes[(i + 1) % len(nodes)]])
    pd.DataFrame(rows).to_csv(root / "elliptic_txs_features.csv", header=False, index=False)
    pd.DataFrame(edges).to_csv(root / "elliptic_txs_edgelist.csv", header=False, index=False)
    pd.DataFrame(labels).to_csv(root / "elliptic_txs_classes.csv", header=False, index=False)


def test_raw_sanity_writes_diagnostics(tmp_path):
    data_dir, output_dir = tmp_path / "data", tmp_path / "sanity"
    data_dir.mkdir()
    _write_standin(data_dir)
    config = {
        "dataset": {"data_dir": str(data_dir), "cutoff": 8, "verify_canonical_counts": False},
        "models_config": {"trees": 5}, "seeds": [1, 2], "bootstrap": {"draws": 20},
        "sanity": {"reference_f1": 0.821, "tolerance": 0.02, "output_dir": str(output_dir)},
    }
    _, summary = run_raw_sanity(config)
    assert summary["status"] in {"close", "divergent"}
    assert summary["diagnostics"]["cutoff_timestep"] == 8
    assert (output_dir / "metrics.csv").exists()
