"""Steps 2-3 for the Allen Sound Life B-cell data.

Step 2: match blood draws across modalities on sample.sampleKitGuid, check each kit maps to one
        donor and that visit/age agree, write samples.csv + a report of discarded samples.
Step 3: subset the B/plasma h5ad in backed mode to matched samples, split donors, normalize
        (1e4 + log1p), pick HVGs on training donors only, apply that gene list everywhere.
"""

import argparse
import json
import sys
from pathlib import Path

import anndata as ad
import numba
import numpy as np
import pandas as pd
import scanpy as sc
from threadpoolctl import threadpool_limits

KIT, DONOR, VISIT, AGE, YEAR = (
    "sample.sampleKitGuid",
    "subject.subjectGuid",
    "sample.visitName",
    "sample.subjectAgeAtDraw",
    "sample.drawYear",
)


def main():
    """Match Allen samples and prepare training-selected RNA genes."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from rna2flow.data import make_donor_split
    from rna2flow.preprocessing import normalize_log1p_sparse

    p = argparse.ArgumentParser()
    p.add_argument("--raw-dir", "--allen-dir", default="data/allen")
    p.add_argument("--rna-file", type=Path, help="Override the raw RNA h5ad path")
    p.add_argument(
        "--flow-fractions", type=Path, help="Override the flow fractions CSV path"
    )
    p.add_argument(
        "--flow-events", type=Path, help="Override the labeled flow events CSV path"
    )
    p.add_argument("--out-dir", default="data/allen_processed")
    p.add_argument("--n-hvg", type=int, default=10000)
    p.add_argument("--max-cells", type=int, default=3000, help="per sample")
    p.add_argument("--pop-col", default="AIFI_L3")
    p.add_argument("--val-frac", type=float, default=0.17)
    p.add_argument("--test-frac", type=float, default=0.17)
    p.add_argument(
        "--age-bins",
        type=float,
        nargs="+",
        help="Age-class edges for donor-stratified train/validation/test splits",
    )
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    raw_dir, out = Path(args.raw_dir), Path(args.out_dir)
    rna_path = args.rna_file or raw_dir / "sound_life_b_plasma.h5ad"
    fractions_path = (
        args.flow_fractions or raw_dir / "sound-life_bcell_population_fractions.csv"
    )
    events_path = args.flow_events or raw_dir / "sound-life_bcell_labeled-events.csv"
    out.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- step 2: match samples
    rna = ad.read_h5ad(rna_path, backed="r")  # obs only; X stays on disk
    rna_meta = (
        rna.obs[[KIT, DONOR, VISIT, AGE, YEAR]]
        .astype({KIT: str, DONOR: str, VISIT: str})
        .drop_duplicates()
    )

    flow_meta = pd.read_csv(
        fractions_path,
        usecols=[KIT, DONOR, VISIT, AGE],
    ).drop_duplicates()
    flow_event_kits = set(pd.read_csv(events_path, usecols=[KIT])[KIT].unique())

    # each kit must map to exactly one donor / visit / age within a modality
    for name, df in [("rna", rna_meta), ("flow", flow_meta)]:
        dup = df.groupby(KIT).nunique()
        bad = dup[(dup[[DONOR, VISIT, AGE]] > 1).any(axis=1)]
        if len(bad):
            raise ValueError(f"{name}: kits with conflicting metadata:\n{bad}")

    rna_kits, flow_kits = set(rna_meta[KIT]), set(flow_meta[KIT]) & flow_event_kits
    shared = rna_kits & flow_kits

    report = pd.DataFrame({KIT: sorted(rna_kits | flow_kits | flow_event_kits)})
    report["in_rna"] = report[KIT].isin(rna_kits)
    report["in_flow_fractions"] = report[KIT].isin(set(flow_meta[KIT]))
    report["in_flow_events"] = report[KIT].isin(flow_event_kits)

    # cross-modality consistency on the shared kits
    m = flow_meta.merge(rna_meta, on=KIT, suffixes=("_flow", "_rna"))
    m["donor_ok"] = m[f"{DONOR}_flow"] == m[f"{DONOR}_rna"]
    m["visit_ok"] = m[f"{VISIT}_flow"] == m[f"{VISIT}_rna"]
    m["age_ok"] = m[f"{AGE}_flow"] == m[f"{AGE}_rna"]
    report = report.merge(
        m[[KIT, "donor_ok", "visit_ok", "age_ok", YEAR]], on=KIT, how="left"
    )
    report["kept"] = report[KIT].isin(shared) & report[
        ["donor_ok", "visit_ok", "age_ok"]
    ].fillna(False).all(axis=1)
    report.to_csv(out / "match_report.csv", index=False)

    n_rna_only = (report.in_rna & ~report.kept).sum()
    n_flow_dropped = (
        (report.in_flow_fractions | report.in_flow_events) & ~report.kept
    ).sum()
    print(
        f"[match] rna kits={len(rna_kits)} flow kits={len(flow_kits)} shared={len(shared)} kept={report.kept.sum()}"
    )
    print(f"[match] discarded: {n_rna_only} RNA-only kits, {n_flow_dropped} flow kits")
    mismatch = report[report[KIT].isin(shared) & ~report.kept]
    if len(mismatch):
        print("[match] WARNING metadata mismatches on shared kits:\n", mismatch)

    kept = m[m[KIT].isin(report.loc[report.kept, KIT])]
    samples = (
        pd.DataFrame(
            {
                "sample_id": kept[KIT],
                "donor_id": kept[f"{DONOR}_rna"],
                "visit": kept[f"{VISIT}_rna"],
                "draw_year": kept[YEAR],
                "age": kept[f"{AGE}_rna"],
            }
        )
        .sort_values(["donor_id", "visit"])
        .reset_index(drop=True)
    )
    samples["day"] = samples.visit.str.extract(r"Day (\d+)", expand=False).astype(int)
    samples.to_csv(out / "samples.csv", index=False)
    print(samples.groupby(["visit", "draw_year"]).size().rename("n_samples"))

    # donor split first so HVG selection never sees val/test donors
    split = make_donor_split(
        out / "samples.csv",
        out / "split.json",
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        seed=args.seed,
        age_bins=args.age_bins,
    )
    print(
        "[split]",
        {
            k: f"{len(v)} samples / {samples[samples.sample_id.isin(v)].donor_id.nunique()} donors"
            for k, v in split.items()
        },
    )

    # ---------------------------------------------------------------- step 3: RNA matrix
    # pick rows from obs, subsample per sample, then read only those rows from disk
    kit = rna.obs[KIT].astype(str).values
    rng = np.random.default_rng(args.seed)
    keep = []
    for sid in samples.sample_id:
        idx = np.flatnonzero(kit == sid)
        keep.append(rng.choice(idx, min(len(idx), args.max_cells), replace=False))
    keep = np.sort(np.concatenate(keep))
    print(f"[rna] reading {len(keep)} / {rna.n_obs} cells from disk")

    adata = rna[keep].to_memory()
    rna.file.close()

    # confirm where counts live: X should be raw integer UMIs, no .raw, no layers
    X = adata.X
    print(
        f"[rna] X: {type(X).__name__} dtype={X.dtype} raw={adata.raw is not None} layers={list(adata.layers)}"
    )
    vals = X.data if hasattr(X, "data") else np.asarray(X).ravel()
    assert np.allclose(vals[:100000], np.round(vals[:100000])), (
        "X is not integer counts; check .raw/.layers"
    )
    del X, vals  # release references to the uint16 count matrix before conversion

    adata.obs["sample_id"] = adata.obs[KIT].astype(str)
    adata.obs["donor_id"] = adata.obs[DONOR].astype(str)
    sid2split = {s: k for k, v in split.items() for s in v}
    adata.obs["split"] = adata.obs.sample_id.map(sid2split).astype("category")
    adata.obs["population"] = adata.obs[args.pop_col].astype(str)

    print(
        "[rna] normalizing sparse counts in 1,000-cell chunks, then log1p", flush=True
    )
    normalize_log1p_sparse(adata)  # raw counts remain in the source h5ad
    print(
        f"[rna] normalized; largest logged value={adata.X.data.max():.4f}", flush=True
    )

    # HVGs from training donors only, then a fixed gene list for everyone
    # The local numerical stack segfaults here with its default thread counts.
    numba.set_num_threads(1)
    train = adata[adata.obs.split == "train"].copy()
    print(
        f"[hvg] selecting {args.n_hvg} genes from {train.n_obs} training cells",
        flush=True,
    )
    with threadpool_limits(limits=1):
        sc.pp.filter_genes(train, min_cells=10)
        sc.pp.highly_variable_genes(
            train, n_top_genes=args.n_hvg, batch_key="sample_id", flavor="seurat"
        )
    hvg = train.var_names[train.var.highly_variable].tolist()
    with open(out / "hvg_genes.json", "w") as f:
        json.dump(hvg, f)
    del train

    adata = adata[:, hvg].copy()
    print(f"[rna] saving {adata.n_obs} cells x {adata.n_vars} genes", flush=True)
    adata.write_h5ad(out / "rna.h5ad")
    print(adata)
    print(
        adata.obs.groupby("split", observed=True).agg(
            cells=("sample_id", "size"), samples=("sample_id", "nunique")
        )
    )


if __name__ == "__main__":
    main()
