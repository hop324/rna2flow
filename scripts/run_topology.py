"""Topology comparison of real vs generated flow, for one model or every Allen trial."""

import argparse
import json
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from rna2flow.cli import add_path_arguments, load_cli_config
from rna2flow.data import load_config, load_split
from rna2flow.models import RNA2Flow
from rna2flow.topology import (
    compare_sample,
    persistence_diagrams,
    plot_diagrams,
    plot_sample_comparison,
    results_table,
)


def dense_rows(matrix, idx):
    vals = matrix[np.sort(idx)]
    return np.asarray(
        vals.toarray() if hasattr(vals, "toarray") else vals, dtype=np.float32
    )


def save_bar_plots(table, out, label_col="sample_id", prefix="bars"):
    for scale in ("raw", "scale_free"):
        for metric in sorted(set(table.metric)):
            sub = table[(table.scale == scale) & (table.metric == metric)]
            if sub.empty:
                continue
            sub = (
                sub.rename(columns={label_col: "sample_id"})
                if label_col != "sample_id"
                else sub
            )
            fig = plot_sample_comparison(
                sub,
                metric=metric,
                title=f"{metric}, {scale}",
                path=out / f"{prefix}_{metric}_{scale}.png",
            )
            plt.close(fig)


def run_model(args, cfg, out):
    out.mkdir(parents=True, exist_ok=True)
    run_dir = Path(cfg["out_dir"])
    split = load_split(cfg["split_path"], cfg.get("trial"))
    ids = list(split[args.split])
    if args.sample_id:
        ids = [s for s in ids if s in set(args.sample_id)]
    if not ids:
        raise ValueError(f"No samples selected from the {args.split} split")

    ckpt = torch.load(
        run_dir / "generator.pt", map_location=args.device, weights_only=False
    )
    stats = torch.load(run_dir / "flow_stats.pt", map_location="cpu", weights_only=True)
    mean, std = stats["mean"].numpy(), stats["std"].numpy()

    data_dir = Path(cfg["data_dir"])
    rna = ad.read_h5ad(data_dir / "rna.h5ad")
    flow = ad.read_h5ad(data_dir / "flow.h5ad")
    if list(rna.var_names) != ckpt["genes"] or list(flow.var_names) != ckpt["markers"]:
        raise ValueError("RNA genes or flow markers do not match the checkpoint")
    rna_groups = rna.obs.groupby("sample_id", observed=True).indices
    flow_groups = flow.obs.groupby("sample_id", observed=True).indices
    by_sample = flow.obs.groupby("sample_id", observed=True)
    donor_of = by_sample["donor_id"].first().astype(str).to_dict()
    day_of = by_sample["day"].first().to_dict() if "day" in flow.obs else {}

    model = RNA2Flow(rna.n_vars, flow.n_vars, **ckpt["cfg"]["model"]).to(args.device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    gen_rng = torch.Generator(device=args.device).manual_seed(args.seed)

    def real_flow(sid):
        return (dense_rows(flow.X, flow_groups[sid]) - mean) / std

    def generate(sid):
        x = torch.from_numpy(dense_rows(rna.X, rna_groups[sid])).to(args.device)
        # noise draws per cell to reach n_cells
        draws = int(np.ceil(args.n_cells / len(x)))
        with torch.no_grad():
            z = torch.cat([model.encode(x[i : i + 512]) for i in range(0, len(x), 512)])
            z = z.repeat_interleave(draws, dim=0)
            noise = torch.randn(
                len(z),
                model.noise_dim,
                generator=gen_rng,
                device=z.device,
                dtype=z.dtype,
            )
            return (
                model.decoder(torch.cat([z, noise], 1)).cpu().numpy().astype(np.float64)
            )

    # other-donor reference: next sample from a different donor
    pool = ids + [s for v in split.values() for s in v if s not in ids]
    ph = {
        "dtm_mass": args.dtm_mass,
        "max_dim": args.max_dim,
        "n_landmarks": args.n_landmarks,
    }

    rows = []
    for i, sid in enumerate(ids):
        if sid not in rna_groups or sid not in flow_groups:
            print(f"skip {sid}: missing RNA or flow cells")
            continue
        real = real_flow(sid)
        gen = generate(sid)
        np.save(out / f"generated_{sid}.npy", gen)
        other_sid = next(
            (
                s
                for s in pool[i + 1 :] + pool[:i]
                if s in flow_groups and donor_of.get(s) != donor_of.get(sid)
            ),
            None,
        )
        other = real_flow(other_sid) if other_sid else None
        for scale_free in (False, True):
            res = compare_sample(
                real,
                gen,
                other_real=other,
                n_cells=args.n_cells,
                n_repeats=args.n_repeats,
                top_k=args.top_k,
                scale_free=scale_free,
                seed=args.seed,
                **ph,
            )
            t = results_table({sid: res})
            t["scale"] = "scale_free" if scale_free else "raw"
            t["donor_id"] = donor_of.get(sid)
            t["day"] = day_of.get(sid)
            t["other_sample"] = other_sid
            t["trial"] = cfg.get("trial")
            rows.append(t)
        r = rows[-2][rows[-2].metric == "H0_top"].set_index("comparison")["mean"]
        print(
            f"  [{i + 1}/{len(ids)}] {sid}: H0_top raw  gen {r.get('gen', np.nan):.2f}  "
            f"floor {r.get('floor', np.nan):.2f}  other {r.get('other_donor', np.nan):.2f}",
            flush=True,
        )

        rng = np.random.default_rng(args.seed)
        n = min(args.n_cells, len(real), len(gen))
        dr = persistence_diagrams(
            real[rng.choice(len(real), n, replace=False)], rng=rng, **ph
        )
        dg = persistence_diagrams(
            gen[rng.choice(len(gen), n, replace=False)], rng=rng, **ph
        )
        fig = plot_diagrams(
            dr,
            dg,
            title=f"{sid}: real vs generated",
            top_k=args.top_k,
            dims=range(args.max_dim + 1),
            path=out / f"diagrams_{sid}.png",
        )
        plt.close(fig)

    table = pd.concat(rows, ignore_index=True)
    table.to_csv(out / "topology_results.csv", index=False)
    save_bar_plots(table, out)
    return table


def trial_configs(args, cfg):
    if cfg.get("trial") is not None:
        raise ValueError(
            "--all-trials requires a base config, not an individual trial config"
        )
    data_root = Path(cfg["data_dir"]) / "trials"
    out_root = Path(cfg["out_dir"]) / "trials"
    split_path = Path(args.split_path) if args.split_path else data_root / "split.json"
    with split_path.open(encoding="utf-8") as f:
        splits = json.load(f)
    if (
        not isinstance(splits, dict)
        or not splits
        or {"train", "val", "test"} <= splits.keys()
    ):
        raise ValueError(f"Expected a nonempty multi-trial split file: {split_path}")
    for path in out_root.glob("topology_*"):
        if path.is_file():
            raise FileExistsError(f"Topology summary already exists: {path}")
    configs = []
    for trial in sorted(splits, key=int):
        trial_out = out_root / trial
        trial_cfg = load_config(trial_out / "config.yaml")
        if str(trial_cfg.get("trial")) != trial:
            raise ValueError(f"Trial identity mismatch in {trial_out / 'config.yaml'}")
        trial_cfg.update(
            data_dir=str(data_root / trial),
            out_dir=str(trial_out),
            split_path=str(split_path),
        )
        for path in (
            data_root / trial / "rna.h5ad",
            data_root / trial / "flow.h5ad",
            trial_out / "generator.pt",
            trial_out / "flow_stats.pt",
        ):
            if not path.is_file():
                raise FileNotFoundError(f"Trial {trial} input not found: {path}")
        if (trial_out / "topology").exists():
            raise FileExistsError(f"Topology output already exists for trial {trial}")
        configs.append((trial, trial_cfg))
    return out_root, configs


def summarize_trials(table, out_root):
    table.to_csv(out_root / "topology_all_trials.csv", index=False)
    per_trial = (
        table.groupby(["trial", "scale", "comparison", "metric"])["mean"]
        .agg(mean="mean", sd="std")
        .reset_index()
    )
    per_trial["trial"] = "trial " + per_trial["trial"].astype(str)
    per_trial.to_csv(out_root / "topology_by_trial.csv", index=False)
    save_bar_plots(per_trial, out_root, label_col="trial", prefix="topology_by_trial")

    wide = (
        table[table.metric == "H0_top"]
        .pivot_table(
            index=["trial", "sample_id", "scale"], columns="comparison", values="mean"
        )
        .reset_index()
    )
    if "other_donor" in wide:
        span = wide["other_donor"] - wide["floor"]
        wide["normalized"] = np.where(
            span > 0, (wide["gen"] - wide["floor"]) / span, np.nan
        )
    wide["gen_over_floor"] = wide["gen"] / wide["floor"]
    wide.to_csv(out_root / "topology_H0_top_per_sample.csv", index=False)
    summary = wide.groupby("scale")[
        ["gen", "floor", "other_donor", "gen_over_floor"]
    ].agg(["mean", "std"])
    print("\nH0_top over all trials and test samples:\n", summary.round(2).to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/allen.yaml")
    add_path_arguments(p)
    p.add_argument(
        "--all-trials",
        action="store_true",
        help="Run every trial in <data-dir>/trials/split.json with its own model",
    )
    p.add_argument("--split", choices=["train", "val", "test"], default="test")
    p.add_argument(
        "--sample-id", action="append", help="Only these samples; repeatable"
    )
    p.add_argument(
        "--n-cells", type=int, default=2000, help="Cells per cloud per repeat"
    )
    p.add_argument("--n-repeats", type=int, default=10)
    p.add_argument(
        "--top-k", type=int, default=8, help="About the number of gated populations"
    )
    p.add_argument(
        "--dtm-mass",
        type=float,
        default=0.0025,
        help="Keep well below the smallest population fraction",
    )
    p.add_argument("--max-dim", type=int, default=1, choices=[0, 1], help="0 skips H1")
    p.add_argument("--n-landmarks", type=int, default=250, help="Landmarks for H1")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--out", type=Path, default=None, help="Output folder (single model only)"
    )
    args = p.parse_args()

    cfg = load_cli_config(args)
    if not args.all_trials:
        table = run_model(args, cfg, args.out or Path(cfg["out_dir"]) / "topology")
        print(
            table[table.metric == "H0_top"]
            .groupby(["scale", "comparison"])["mean"]
            .agg(["mean", "std"])
            .round(2)
            .to_string()
        )
        return
    if args.out or args.sample_id:
        p.error("--out and --sample-id cannot be used with --all-trials")
    out_root, configs = trial_configs(args, cfg)
    tables = []
    for trial, trial_cfg in configs:
        print(f"Trial {trial}", flush=True)
        tables.append(
            run_model(args, trial_cfg, Path(trial_cfg["out_dir"]) / "topology")
        )
    summarize_trials(pd.concat(tables, ignore_index=True), out_root)
    print(f"\nWrote {out_root}")


if __name__ == "__main__":
    main()
