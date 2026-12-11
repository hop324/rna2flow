"""Normalize, log, and pick HVGs from a raw-count scRNA h5ad. Expects obs columns sample_id, donor_id."""

import argparse

import anndata as ad
import numpy as np
import scanpy as sc


def main():
    """Subsample and preprocess RNA counts, retaining highly variable genes."""
    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("--out", default="data/processed/rna.h5ad")
    p.add_argument("--n-hvg", type=int, default=2000)
    p.add_argument("--max-cells", type=int, default=3000, help="per sample")
    p.add_argument(
        "--pop-col",
        default=None,
        help="obs column with cell type labels to copy into 'population'",
    )
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    adata = ad.read_h5ad(args.input)

    # subsample per sample to keep memory sane
    rng = np.random.default_rng(args.seed)
    keep = []
    for _, idx in adata.obs.groupby("sample_id", observed=True).indices.items():
        keep.extend(rng.choice(idx, min(len(idx), args.max_cells), replace=False))
    adata = adata[np.sort(keep)].copy()

    sc.pp.filter_genes(adata, min_cells=10)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=args.n_hvg, batch_key="sample_id")
    adata = adata[:, adata.var.highly_variable].copy()

    if args.pop_col:
        adata.obs["population"] = adata.obs[args.pop_col].astype(str)

    adata.write_h5ad(args.out)
    print(adata)


if __name__ == "__main__":
    main()
