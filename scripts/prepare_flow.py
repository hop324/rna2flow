"""Read FCS files into one arcsinh-transformed h5ad.

manifest.csv needs columns: fcs_path, sample_id, donor_id.
Gating labels aren't in raw FCS, so a 'population' column has to be joined in separately.
"""

import argparse

import anndata as ad
import flowio
import numpy as np
import pandas as pd


def main():
    """Convert FCS files from a manifest into transformed flow data."""
    p = argparse.ArgumentParser()
    p.add_argument("manifest")
    p.add_argument("--out", default="data/processed/flow.h5ad")
    p.add_argument(
        "--markers",
        nargs="+",
        default=None,
        help="channel names to keep; default all fluorescence",
    )
    p.add_argument(
        "--cofactor", type=float, default=150.0
    )  # ~150 for spectral flow, 5 for CyTOF
    p.add_argument("--max-cells", type=int, default=10000, help="per sample")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    manifest = pd.read_csv(args.manifest)

    Xs, obs, channels = [], [], None
    for row in manifest.itertuples():
        fcs = flowio.FlowData(row.fcs_path)
        names = [
            fcs.channels[str(i + 1)].get("pns") or fcs.channels[str(i + 1)]["pnn"]
            for i in range(fcs.channel_count)
        ]
        X = np.reshape(
            np.asarray(fcs.events, dtype=np.float32), (-1, fcs.channel_count)
        )

        if args.markers:
            cols = [names.index(m) for m in args.markers]
        else:
            cols = [
                i
                for i, n in enumerate(names)
                if not n.upper().startswith(("FSC", "SSC", "TIME"))
            ]
        if channels is None:
            channels = [names[i] for i in cols]

        X = X[:, cols]
        if len(X) > args.max_cells:
            X = X[rng.choice(len(X), args.max_cells, replace=False)]
        Xs.append(np.arcsinh(X / args.cofactor).astype(np.float32))
        obs.append(
            pd.DataFrame(
                {"sample_id": row.sample_id, "donor_id": row.donor_id},
                index=range(len(X)),
            )
        )

    adata = ad.AnnData(np.vstack(Xs), obs=pd.concat(obs, ignore_index=True))
    adata.var_names = channels
    adata.obs_names = [f"f{i}" for i in range(adata.n_obs)]
    adata.write_h5ad(args.out)
    print(adata)


if __name__ == "__main__":
    main()
