"""Build flow.h5ad.

allen: Allen Sound Life labeled B-cell events -> flow.h5ad next to rna.h5ad. Run prepare_allen first:
       this only reads its samples.csv (the matched draws), split.json (the donor split) and
       rna.h5ad (to report how population names line up); it writes flow.h5ad and nothing else.
fcs:   FCS files listed in a manifest (fcs_path, sample_id, donor_id) -> arcsinh-transformed h5ad.
       Gating labels aren't in raw FCS, so a 'population' column has to be joined in separately.
"""

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

KIT, DONOR, VISIT = "sample.sampleKitGuid", "subject.subjectGuid", "sample.visitName"
LABEL, ISOTYPE = "flow.cellType", "flow.isotype"
SPLITS = ["train", "val", "test"]

# The per-population loss pairs RNA and flow cells by exact name, so both use these shared names.
# In the events file, "CD27+ effector" equals the fractions file's "Core memory" in every draw, and
# "CD27- effector" equals its CD27+ and CD27- effector combined. check_event_labels verifies this.
SHARED_FROM_EVENTS = {
    "CD27+ effector B cell": "Core memory B cell",
    "CD27- effector B cell": "Effector B cell",
}
SHARED_FROM_RNA = {  # AIFI_L3; "Activated memory B cell" has no flow gate and stays RNA-only
    "Core naive B cell": "Naive B cell",
    "ISG+ naive B cell": "Naive B cell",
    "CD27+ effector B cell": "Effector B cell",
    "CD27- effector B cell": "Effector B cell",
}
METADATA = {
    KIT,
    DONOR,
    VISIT,
    "cohort.cohortGuid",
    "subject.ageGroup",
    LABEL,
    ISOTYPE,
    "CXCR3_pos",
    "CD69_pos",
}
GATING = {"Viability", "Lin"}  # used upstream to gate live, lineage-negative cells


def check_event_labels(events, fractions, sample_ids, atol=1e-6):
    """Per draw, event-label shares must equal the published fractions under SHARED_FROM_EVENTS."""
    frac = fractions[fractions[KIT].isin(sample_ids)].pivot(
        index=KIT, columns=LABEL, values="flow.frac_live_cells"
    )
    frac = frac.div(frac.sum(axis=1), axis=0)  # % of live cells -> share of B cells
    frac_shared = (
        frac.T.groupby(
            lambda c: {
                "Core memory B cell": "Core memory B cell",
                "CD27+ effector B cell": "Effector B cell",
                "CD27- effector B cell": "Effector B cell",
            }.get(c, c)
        )
        .sum()
        .T
    )
    ev_shared = (
        events.assign(pop=events[LABEL].astype(str).replace(SHARED_FROM_EVENTS))
        .groupby(events[KIT].astype(str))
        .pop.value_counts(normalize=True)
        .unstack(fill_value=0)
    )
    ev_shared = ev_shared.reindex(
        index=frac_shared.index, columns=frac_shared.columns, fill_value=0
    )
    diff = (ev_shared - frac_shared).abs().max()
    if (diff > atol).any():
        raise ValueError(
            f"Event labels no longer match the population fractions:\n{diff[diff > atol]}"
        )
    return diff


def allen(args):
    """Prepare labeled Allen flow events for the matched RNA samples."""
    raw_dir, out = Path(args.raw_dir), Path(args.out_dir)
    fractions_path = (
        args.flow_fractions or raw_dir / "sound-life_bcell_population_fractions.csv"
    )
    events_path = args.flow_events or raw_dir / "sound-life_bcell_labeled-events.csv"
    samples = pd.read_csv(out / "samples.csv")
    split = json.loads((out / "split.json").read_text())
    sid2split = {s: name for name, ids in split.items() for s in ids}
    assert set(samples.sample_id) <= set(sid2split), (
        "samples.csv has draws missing from split.json"
    )

    cats = {
        c: "category"
        for c in (
            KIT,
            DONOR,
            VISIT,
            "cohort.cohortGuid",
            "subject.ageGroup",
            LABEL,
            ISOTYPE,
        )
    }
    events = pd.read_csv(events_path, dtype=cats)
    events = events[events[KIT].isin(set(samples.sample_id))].reset_index(drop=True)
    missing = set(samples.sample_id) - set(events[KIT].astype(str))
    assert not missing, f"no flow events for {sorted(missing)}"

    check_event_labels(
        events,
        pd.read_csv(fractions_path),
        samples.sample_id,
    )
    print("[flow] event labels match the population fractions under the shared names")

    # subsample each draw uniformly, which keeps its population composition
    kit = events[KIT].astype(str).to_numpy()
    rng = np.random.default_rng(args.seed)
    keep = np.concatenate(
        [
            np.sort(rng.choice(idx, min(len(idx), args.max_cells), replace=False))
            for idx in (np.flatnonzero(kit == s) for s in samples.sample_id)
        ]
    )
    ev = events.iloc[keep]

    # markers are released already transformed to roughly 0-1, so they are kept as is;
    # training standardizes them with training-donor statistics
    markers = [
        c
        for c in events.columns
        if c not in METADATA | (set() if args.keep_gating else GATING)
    ]
    per_sample = samples.set_index("sample_id")
    sid = ev[KIT].astype(str).to_numpy()
    obs = pd.DataFrame(
        {
            "sample_id": sid,
            "donor_id": ev[DONOR].astype(str).to_numpy(),
            "split": pd.Categorical([sid2split[s] for s in sid], SPLITS),
            "day": per_sample.loc[sid, "day"].to_numpy(),
            "population": ev[LABEL].astype(str).replace(SHARED_FROM_EVENTS).to_numpy(),
            "flow_label_raw": ev[LABEL].astype(str).to_numpy(),
            "isotype": ev[ISOTYPE].astype(str).to_numpy(),
        },
        index=[f"f{i}" for i in range(len(ev))],
    )
    assert (
        obs.donor_id.to_numpy() == per_sample.loc[sid, "donor_id"].to_numpy()
    ).all(), "donor mismatch"

    X = ev[markers].to_numpy(np.float32)
    assert np.isfinite(X).all(), "non-finite marker values"
    flow = ad.AnnData(X, obs=obs)
    flow.var_names = markers
    flow.write_h5ad(out / "flow.h5ad")
    print(
        f"[flow] wrote {out / 'flow.h5ad'}: {flow.n_obs:,} events x {flow.n_vars} markers"
    )
    print(
        flow.obs.groupby("split", observed=True)
        .agg(
            donors=("donor_id", "nunique"),
            samples=("sample_id", "nunique"),
            events=("sample_id", "size"),
        )
        .to_string()
    )

    # rna.h5ad is prepare_allen's finished output: read only, and report how its names line up
    rna = ad.read_h5ad(out / "rna.h5ad", backed="r")
    rna_pops = set(rna.obs["population"].astype(str))
    rna.file.close()
    shared = rna_pops & set(flow.obs.population)
    print(
        f"[flow] {len(shared)} population names shared with rna.h5ad; "
        f"RNA only: {sorted(rna_pops - shared)}, flow only: {sorted(set(flow.obs.population) - shared)}"
    )
    if rna_pops != {SHARED_FROM_RNA.get(p, p) for p in rna_pops}:
        print(
            "[flow] rna.h5ad still uses AIFI_L3 names; map them with SHARED_FROM_RNA where prepare_allen "
            "sets obs['population'] so the per-population loss can pair naive and effector cells"
        )


def fcs(args):
    """Prepare transformed flow data from an FCS manifest."""
    import flowio

    rng = np.random.default_rng(args.seed)
    manifest = pd.read_csv(args.manifest)

    Xs, obs, channels = [], [], None
    for row in manifest.itertuples():
        f = flowio.FlowData(row.fcs_path)
        names = [
            f.channels[str(i + 1)].get("pns") or f.channels[str(i + 1)]["pnn"]
            for i in range(f.channel_count)
        ]
        X = np.reshape(np.asarray(f.events, dtype=np.float32), (-1, f.channel_count))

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


def main():
    """Parse the flow source and prepare its data."""
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="source", required=True)

    a = sub.add_parser("allen", help="Allen Sound Life labeled events CSV")
    a.add_argument("--raw-dir", "--allen-dir", default="data/allen")
    a.add_argument(
        "--flow-fractions", type=Path, help="Override the flow fractions CSV path"
    )
    a.add_argument(
        "--flow-events", type=Path, help="Override the labeled flow events CSV path"
    )
    a.add_argument(
        "--out-dir",
        default="data/allen_processed",
        help="prepare_allen output; flow.h5ad is written here",
    )
    a.add_argument("--max-cells", type=int, default=10000, help="per sample")
    a.add_argument(
        "--keep-gating",
        action="store_true",
        help="keep the Viability and Lin channels as markers",
    )
    a.add_argument("--seed", type=int, default=0)
    a.set_defaults(run=allen)

    f = sub.add_parser("fcs", help="FCS files listed in a manifest")
    f.add_argument("manifest")
    f.add_argument("--out", default="data/processed/flow.h5ad")
    f.add_argument(
        "--markers",
        nargs="+",
        default=None,
        help="channel names to keep; default all fluorescence",
    )
    f.add_argument(
        "--cofactor", type=float, default=150.0
    )  # ~150 for spectral flow, 5 for CyTOF
    f.add_argument("--max-cells", type=int, default=10000, help="per sample")
    f.add_argument("--seed", type=int, default=0)
    f.set_defaults(run=fcs)

    args = p.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
