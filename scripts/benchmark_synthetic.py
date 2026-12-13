"""Train/resume the benchmark, or inspect saved results without training."""

import argparse
from copy import deepcopy
from pathlib import Path
import sys

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rna2flow.benchmark import DEFAULT_CONFIG, load_saved_run, run_benchmark  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="synthetic_sweep")
    parser.add_argument("--out", default="runs/synthetic_benchmark")
    parser.add_argument("--config", help="Full benchmark YAML; defaults match the notebook")
    parser.add_argument("--cases", nargs="+", help="Optional case IDs, e.g. rna_noise/normal")
    parser.add_argument("--results-only", action="store_true", help="Read saved results; never train or reevaluate")
    args = parser.parse_args()
    if args.results_only:
        results = load_saved_run(args.out)["results"]
        if args.cases:
            results = results[results.case_id.isin(args.cases)]
    else:
        config_path = Path(args.config) if args.config else Path(args.out) / "benchmark_config.yaml"
        config = yaml.safe_load(config_path.read_text()) if config_path.exists() else deepcopy(DEFAULT_CONFIG)
        if args.config and not config_path.exists():
            parser.error(f"Configuration file not found: {config_path}")
        results = run_benchmark(args.data_root, args.out, config, args.cases)
    print(results[results.split == "test"].to_string(index=False))


if __name__ == "__main__":
    main()
