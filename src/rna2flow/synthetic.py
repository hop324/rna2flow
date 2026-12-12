"""Toy paired RNA/flow data with age-dependent composition, for testing the pipeline."""

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

POPS = ["naive_T", "memory_T", "NK", "B", "monocyte", "plasmablast"]
# base frequencies, and how they shift per decade of age
BASE_FREQ = np.array([0.30, 0.20, 0.12, 0.10, 0.26, 0.02])
AGE_SLOPE = np.array([-0.035, 0.025, 0.01, -0.005, 0.005, 0.0])


def simulate(
    out_dir,
    n_donors=60,
    timepoints=2,
    n_genes=30000,
    n_markers=20,
    latent_dim=10,
    rna_cells=(800, 1500),
    flow_cells=(2000, 4000),
    seed=0,
):
    rng = np.random.default_rng(seed)
    k = len(POPS)

    # each population has a latent center; RNA and protein are different readouts of it
    centers = rng.normal(0, 2.5, size=(k, latent_dim))
    gene_load = rng.normal(0, 1, size=(latent_dim, n_genes)) / np.sqrt(latent_dim)
    marker_load = rng.normal(0, 1, size=(latent_dim, n_markers)) / np.sqrt(latent_dim)
    # protein-only variation not visible in RNA
    protein_only = rng.normal(0, 0.6, size=(k, n_markers))

    rna_X, rna_obs, flow_X, flow_obs, samples = [], [], [], [], []
    for d in range(n_donors):
        age = rng.uniform(25, 90)
        donor = f"D{d:03d}"
        for t in range(timepoints):
            sid = f"{donor}_T{t}"
            freq = np.clip(BASE_FREQ + AGE_SLOPE * (age - 55) / 10, 0.005, None)
            freq = rng.dirichlet(freq * 200)
            samples.append(
                {
                    "sample_id": sid,
                    "donor_id": donor,
                    "age": round(age, 1),
                    "timepoint": t,
                }
            )

            # RNA: drop most plasmablasts to mimic loss during scRNA processing
            n = rng.integers(*rna_cells)
            rna_freq = freq.copy()
            rna_freq[POPS.index("plasmablast")] *= 0.2
            rna_freq /= rna_freq.sum()
            labels = rng.choice(k, size=n, p=rna_freq)
            z = centers[labels] + rng.normal(0, 0.5, size=(n, latent_dim))
            rate = np.exp(np.clip(z @ gene_load, -4, 4))
            counts = rng.poisson(rate)
            rna_X.append(np.log1p(counts / counts.sum(1, keepdims=True) * 1e4))
            rna_obs.append(
                pd.DataFrame(
                    {
                        "sample_id": sid,
                        "donor_id": donor,
                        "population": np.array(POPS)[labels],
                    }
                )
            )

            n = rng.integers(*flow_cells)
            labels = rng.choice(k, size=n, p=freq)
            z = centers[labels] + rng.normal(0, 0.5, size=(n, latent_dim))
            intensity = (
                np.exp(np.tanh(z @ marker_load) * 3 + protein_only[labels]) * 200
            )
            intensity += rng.normal(0, 30, size=intensity.shape)
            flow_X.append(np.arcsinh(intensity / 150))
            flow_obs.append(
                pd.DataFrame(
                    {
                        "sample_id": sid,
                        "donor_id": donor,
                        "population": np.array(POPS)[labels],
                    }
                )
            )

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rna_obs = pd.concat(rna_obs, ignore_index=True).rename(lambda i: f"r{i}")
    rna = ad.AnnData(np.vstack(rna_X).astype(np.float32), obs=rna_obs)
    rna.var_names = [f"gene{i}" for i in range(n_genes)]
    rna.write_h5ad(out / "rna.h5ad")

    flow_obs = pd.concat(flow_obs, ignore_index=True).rename(lambda i: f"f{i}")
    flow = ad.AnnData(np.vstack(flow_X).astype(np.float32), obs=flow_obs)
    flow.var_names = [f"CD{i}" for i in range(n_markers)]
    flow.write_h5ad(out / "flow.h5ad")

    pd.DataFrame(samples).to_csv(out / "samples.csv", index=False)
    return out
