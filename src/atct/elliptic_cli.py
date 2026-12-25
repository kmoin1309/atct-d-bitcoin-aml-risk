from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from .pilot import run_pilot


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the leakage-audited ATCT-D Elliptic pilot.")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    _, _, summary = run_pilot(config)
    delta = summary["topo_minus_raw_f1"]
    print(f"Elliptic pilot complete: TopoAugmentedRF - RawFeatureRandomForest F1 = {delta['mean']:.4f}; paired 95% CI {delta['paired_bootstrap_95_ci']}")
