"""Prepare, train and evaluate age-stratified donor splits of the Allen dataset."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch
import yaml

from rna2flow.cli import add_path_arguments, load_cli_config


def main():
    """Prepare, train, and evaluate each requested Allen trial."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/allen.yaml")
    add_path_arguments(p)
    p.add_argument("--trials", type=int, required=True)
    p.add_argument("--raw-dir", "--allen-dir", default="data/allen")
    p.add_argument("--rna-file", type=Path, help="Override the raw RNA h5ad path")
    p.add_argument(
        "--flow-fractions", type=Path, help="Override the flow fractions CSV path"
    )
    p.add_argument(
        "--flow-events", type=Path, help="Override the labeled flow events CSV path"
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--n-hvg", type=int, default=10000)
    p.add_argument("--rna-max-cells", type=int, default=3000)
    p.add_argument("--flow-max-cells", type=int, default=10000)
    p.add_argument("--pop-col", default="AIFI_L3")
    p.add_argument("--val-frac", type=float, default=0.17)
    p.add_argument("--test-frac", type=float, default=0.17)
    args = p.parse_args()
    if args.trials < 1:
        p.error("--trials must be positive")
    if not (
        0 < args.val_frac < 1
        and 0 < args.test_frac < 1
        and args.val_frac + args.test_frac < 1
    ):
        p.error("validation and test fractions must be positive and sum to less than 1")
    if min(args.n_hvg, args.rna_max_cells, args.flow_max_cells) < 1:
        p.error("gene and cell limits must be positive")

    cfg = load_cli_config(args)
    data_root = (Path(cfg["data_dir"]) / "trials").resolve()
    output_root = (Path(cfg["out_dir"]) / "trials").resolve()
    split_path = (
        Path(args.split_path).resolve() if args.split_path else data_root / "split.json"
    )
    data_dirs = [data_root / str(i) for i in range(args.trials)]
    output_dirs = [output_root / str(i) for i in range(args.trials)]
    if (
        data_root == output_root
        or data_root in output_root.parents
        or output_root in data_root.parents
    ):
        p.error("trial data and output directories must not overlap")
    if (
        split_path == data_root
        or split_path == output_root
        or output_root in split_path.parents
        or any(split_path == path or path in split_path.parents for path in data_dirs)
    ):
        p.error("--split-path must not be inside a trial data or output directory")
    for path in [split_path, *data_dirs, *output_dirs]:
        if path.exists():
            raise FileExistsError(f"Trial output already exists: {path}")
    if not cfg.get("age_bins"):
        p.error("the configuration must specify at least one age bin edge")

    scripts = Path(__file__).resolve().parent
    flow_inputs = []
    for flag, value in (
        ("--flow-fractions", args.flow_fractions),
        ("--flow-events", args.flow_events),
    ):
        if value is not None:
            flow_inputs.extend([flag, str(value)])
    rna_input = ["--rna-file", str(args.rna_file)] if args.rna_file is not None else []
    splits = {}
    for i, data_dir in enumerate(data_dirs):
        seed = cfg["seed"] + i
        subprocess.run(
            [
                sys.executable,
                str(scripts / "prepare_allen.py"),
                "--raw-dir",
                args.raw_dir,
                "--out-dir",
                str(data_dir),
                "--n-hvg",
                str(args.n_hvg),
                "--max-cells",
                str(args.rna_max_cells),
                "--pop-col",
                args.pop_col,
                "--val-frac",
                str(args.val_frac),
                "--test-frac",
                str(args.test_frac),
                "--age-bins",
                *(str(edge) for edge in cfg["age_bins"]),
                "--seed",
                str(seed),
                *rna_input,
                *flow_inputs,
            ],
            check=True,
        )
        local_split = data_dir / "split.json"
        with local_split.open(encoding="utf-8") as f:
            split = json.load(f)
        if any(not split[name] for name in ("train", "val", "test")):
            raise ValueError(f"Trial {i} has an empty train, validation, or test split")
        subprocess.run(
            [
                sys.executable,
                str(scripts / "prepare_allen_flow.py"),
                "allen",
                "--raw-dir",
                args.raw_dir,
                "--out-dir",
                str(data_dir),
                "--max-cells",
                str(args.flow_max_cells),
                "--seed",
                str(seed),
                *flow_inputs,
            ],
            check=True,
        )
        splits[str(i)] = split

    split_path.parent.mkdir(parents=True, exist_ok=True)
    with split_path.open("x", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)
    for data_dir in data_dirs:
        (data_dir / "split.json").unlink()

    for i, (data_dir, output_dir) in enumerate(zip(data_dirs, output_dirs)):
        output_dir.mkdir(parents=True, exist_ok=False)
        trial_cfg = {
            **cfg,
            "data_dir": str(data_dir),
            "split_path": str(split_path),
            "out_dir": str(output_dir),
            "seed": cfg["seed"] + i,
            "trial": i,
        }
        config_path = output_dir / "config.yaml"
        with config_path.open("x", encoding="utf-8") as f:
            yaml.safe_dump(trial_cfg, f, sort_keys=False)
        for script in ("train_generator.py", "train_classifier.py", "evaluate.py"):
            subprocess.run(
                [
                    sys.executable,
                    str(scripts / script),
                    "--config",
                    str(config_path),
                    "--device",
                    args.device,
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
