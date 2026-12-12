"""Transfer real flow cell labels to RNA cells with the trained generator and UOT."""

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch

from rna2flow.cli import add_path_arguments, load_cli_config
from rna2flow.data import load_split
from rna2flow.label_transfer import transport_class_mass
from rna2flow.models import RNA2Flow


def read_rows(matrix, indices):
    """Read sorted rows efficiently from dense or sparse backed AnnData."""
    if len(indices) and indices[-1] - indices[0] + 1 == len(indices):
        values = matrix[indices[0] : indices[-1] + 1]
    else:
        values = matrix[indices]
    if hasattr(values, "toarray"):
        values = values.toarray()
    return np.asarray(values, dtype=np.float32)


def main():
    """Transfer flow cell-type labels to RNA cells using the trained generator."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/default.yaml")
    add_path_arguments(p)
    p.add_argument("--split", choices=["train", "val", "test", "all"], default="all")
    p.add_argument(
        "--sample-id",
        action="append",
        help="Restrict to a sample in the selected split; repeatable",
    )
    p.add_argument(
        "--draws",
        type=int,
        default=10,
        help="Independent generator noise draws per RNA cell",
    )
    p.add_argument("--batch-size", type=int, default=256, help="RNA encoder batch size")
    p.add_argument(
        "--seed", type=int, default=None, help="Noise seed (default: config seed)"
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()
    if args.draws < 1 or args.batch_size < 1:
        p.error("--draws and --batch-size must be positive")

    cfg = load_cli_config(args)
    split = load_split(cfg["split_path"], cfg.get("trial"))
    ids = (
        list(dict.fromkeys(s for values in split.values() for s in values))
        if args.split == "all"
        else split[args.split]
    )
    if args.sample_id:
        unknown = set(args.sample_id) - set(ids)
        if unknown:
            raise ValueError(f"Samples not in {args.split} split: {sorted(unknown)}")
        requested = set(args.sample_id)
        ids = [sid for sid in ids if sid in requested]
    if not ids:
        raise ValueError(f"No samples selected in {args.split} split")

    out = Path(cfg["out_dir"])
    checkpoint = torch.load(
        out / "generator.pt", map_location=args.device, weights_only=False
    )
    stats = torch.load(
        out / "flow_stats.pt", map_location=args.device, weights_only=True
    )
    trained_cfg = checkpoint["cfg"]
    device = torch.device(args.device)
    noise_rng = torch.Generator(device=device).manual_seed(
        cfg["seed"] if args.seed is None else args.seed
    )
    output = args.output or out / f"rna_flow_class_weights_{args.split}.csv"
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")

    rna = ad.read_h5ad(Path(cfg["data_dir"]) / "rna.h5ad", backed="r")
    flow = ad.read_h5ad(Path(cfg["data_dir"]) / "flow.h5ad", backed="r")
    try:
        if (
            list(rna.var_names) != checkpoint["genes"]
            or list(flow.var_names) != checkpoint["markers"]
        ):
            raise ValueError(
                "RNA genes or flow markers do not match the checkpoint in name and order"
            )
        if not rna.obs_names.is_unique:
            raise ValueError("RNA cell identifiers must be unique")
        pop_key = cfg["pop_key"]
        if pop_key not in flow.obs:
            raise ValueError(f"Flow data lacks the cell-type label column {pop_key!r}")
        if "sample_id" not in rna.obs or "sample_id" not in flow.obs:
            raise ValueError("Both modalities must have a sample_id column")
        if (
            "donor_id" not in rna.obs
            or rna.obs.loc[rna.obs["sample_id"].isin(ids), "donor_id"].isna().any()
        ):
            raise ValueError("Selected RNA cells must have donor_id values")
        rna_groups = rna.obs.groupby("sample_id", observed=True).indices
        flow_groups = flow.obs.groupby("sample_id", observed=True).indices
        missing = [
            sid for sid in ids if sid not in rna_groups or sid not in flow_groups
        ]
        if missing:
            raise ValueError(f"Samples missing RNA or flow cells: {missing}")
        selected_flow = flow.obs["sample_id"].isin(ids)
        if flow.obs.loc[selected_flow, pop_key].isna().any():
            raise ValueError("Selected flow cells contain missing cell-type labels")
        labels = sorted(flow.obs.loc[selected_flow, pop_key].astype(str).unique())
        if not labels:
            raise ValueError("No labeled flow cells in selected samples")
        label_index = {label: i for i, label in enumerate(labels)}

        mean = stats["mean"].to(device)
        std = stats["std"].to(device)
        if (
            mean.shape != (flow.n_vars,)
            or std.shape != (flow.n_vars,)
            or not torch.isfinite(mean).all()
            or not torch.isfinite(std).all()
            or (std <= 0).any()
        ):
            raise ValueError("Saved flow standardization statistics are invalid")
        model = RNA2Flow(rna.n_vars, flow.n_vars, **trained_cfg["model"]).to(device)
        model.load_state_dict(checkpoint["model"])
        model.eval()

        frames = []
        with torch.no_grad():
            for sid in ids:
                ri = np.sort(rna_groups[sid])
                fi = np.sort(flow_groups[sid])
                if len(ri) == 0 or len(fi) == 0:
                    raise ValueError(f"Sample {sid} has no RNA or flow cells")
                flow_values = torch.from_numpy(read_rows(flow.X, fi)).to(device)
                flow_values = (flow_values - mean) / std
                if not torch.isfinite(flow_values).all():
                    raise ValueError(f"Sample {sid} has non-finite flow values")
                class_index = torch.tensor(
                    [label_index[str(label)] for label in flow.obs.iloc[fi][pop_key]],
                    dtype=torch.long,
                    device=device,
                )
                encoded = []
                for start in range(0, len(ri), args.batch_size):
                    x = torch.from_numpy(
                        read_rows(rna.X, ri[start : start + args.batch_size])
                    ).to(device)
                    if not torch.isfinite(x).all():
                        raise ValueError(f"Sample {sid} has non-finite RNA values")
                    encoded.append(model.encode(x))
                z = torch.cat(encoded)
                class_mass = torch.zeros(
                    (len(ri), len(labels)), dtype=torch.float64, device=device
                )
                for _ in range(args.draws):
                    noise = torch.randn(
                        (len(z), model.noise_dim),
                        generator=noise_rng,
                        device=device,
                        dtype=z.dtype,
                    )
                    generated = model.decoder(torch.cat([z, noise], dim=1))
                    class_mass += transport_class_mass(
                        generated,
                        flow_values,
                        class_index,
                        len(labels),
                        trained_cfg["ot"],
                    )
                class_mass /= args.draws
                kept = class_mass.sum(dim=1)
                if not torch.isfinite(class_mass).all() or (kept <= 0).any():
                    raise ValueError(
                        f"Sample {sid} has non-finite or zero transported mass"
                    )
                weights = (class_mass / kept[:, None]).cpu().numpy()
                relative_mass = kept.cpu().numpy()
                donors = rna.obs.iloc[ri]["donor_id"]
                frames.append(
                    pd.DataFrame(
                        {
                            "cell_id": np.repeat(
                                rna.obs_names[ri].to_numpy(), len(labels)
                            ),
                            "sample_id": sid,
                            "donor_id": np.repeat(donors.to_numpy(), len(labels)),
                            "flow_class": np.tile(labels, len(ri)),
                            "class_weight": weights.ravel(),
                            "relative_mass": np.repeat(relative_mass, len(labels)),
                            "class_mass": class_mass.cpu().numpy().ravel(),
                        }
                    )
                )
                print(f"Processed {sid}: {len(ri)} RNA cells, {len(fi)} flow cells")

        output.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(frames, ignore_index=True).to_csv(output, index=False)
        print(f"Wrote {output}")
    finally:
        rna.file.close()
        flow.file.close()


if __name__ == "__main__":
    main()
