"""Prepare, train and evaluate independent donor splits of the Allen dataset."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch
import yaml

from rna2flow.data import load_config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/allen.yaml")
    p.add_argument("--trials", type=int, required=True)
    p.add_argument("--allen-dir", default="data/allen")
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
    if not (0 < args.val_frac < 1 and 0 < args.test_frac < 1
            and args.val_frac + args.test_frac < 1):
        p.error("validation and test fractions must be positive and sum to less than 1")
    if min(args.n_hvg, args.rna_max_cells, args.flow_max_cells) < 1:
        p.error("gene and cell limits must be positive")

    cfg = load_config(args.config)
    data_root = Path(cfg["data_dir"]) / "trials"
    output_root = Path(cfg["out_dir"]) / "trials"
    split_path = data_root / "split.json"
    data_dirs = [data_root / str(i) for i in range(args.trials)]
    output_dirs = [output_root / str(i) for i in range(args.trials)]
    for path in [split_path, *data_dirs, *output_dirs]:
        if path.exists():
            raise FileExistsError(f"Trial output already exists: {path}")

    scripts = Path(__file__).resolve().parent
    splits = {}
    for i, data_dir in enumerate(data_dirs):
        seed = cfg["seed"] + i
        subprocess.run(
            [
                sys.executable, str(scripts / "prepare_allen.py"),
                "--allen-dir", args.allen_dir, "--out-dir", str(data_dir),
                "--n-hvg", str(args.n_hvg), "--max-cells", str(args.rna_max_cells),
                "--pop-col", args.pop_col, "--val-frac", str(args.val_frac),
                "--test-frac", str(args.test_frac), "--seed", str(seed),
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
                sys.executable, str(scripts / "prepare_allen_flow.py"), "allen",
                "--allen-dir", args.allen_dir, "--out-dir", str(data_dir),
                "--max-cells", str(args.flow_max_cells), "--seed", str(seed),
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
                    sys.executable, str(scripts / script),
                    "--config", str(config_path), "--device", args.device,
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
