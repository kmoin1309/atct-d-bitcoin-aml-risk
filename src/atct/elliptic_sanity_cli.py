from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from .pilot import run_raw_sanity


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Raw-RF-only Elliptic strict-protocol sanity check.")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    _, summary = run_raw_sanity(config)
    result = summary["raw_feature_rf_f1"]
    print(f"dataset rows: {summary['diagnostics']['dataset_rows']}")
    print(f"Elliptic Raw-RF sanity check: {summary['status']}; F1={result['mean']:.4f}, bootstrap 95% CI={result['bootstrap_95_ci']}")
