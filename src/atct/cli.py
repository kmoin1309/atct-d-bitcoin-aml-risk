from __future__ import annotations

import argparse
from pathlib import Path
import yaml

from .experiment import save_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the ATCT synthetic temporal-graph protocol.")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    summary = save_experiment(config)
    ci = summary["adaptive_minus_static_f1"]["bootstrap_95_ci"]
    print(f"completed {summary['experiment']}: adaptive-static F1={summary['adaptive_minus_static_f1']['mean']:.3f}, 95% CI [{ci[0]:.3f}, {ci[1]:.3f}]")


if __name__ == "__main__":
    main()
