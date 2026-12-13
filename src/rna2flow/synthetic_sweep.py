"""Small, controlled sample-paired sweeps; driven by notebooks/synthetic_sweep.ipynb."""

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from .data import make_donor_split
from .synthetic import AGE_SLOPE, BASE_FREQ, POPS


def _rng(seed, stream):
    """Separate streams prevent changing one knob from changing unrelated draws."""
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(stream)]))


def make_world(
    seed,
    n_donors=40,
    timepoints=1,
    n_cells=2000,
    n_genes=500,
    n_markers=20,
    latent_dim=10,
    calibration_cells=10000,
):
    """Draw one simulation world, reused across every condition of a replicate.

    The modalities have independent cell states. Only sample-level composition
    and shifts are shared. Flow is in transformed marker coordinates.
    """
    if min(n_donors, timepoints, n_cells, n_genes, n_markers, latent_dim) < 1:
        raise ValueError("Simulation dimensions must be positive.")
    if calibration_cells < 2:
        raise ValueError("At least two calibration cells are required.")
    params = _rng(seed, 0)
    k = len(POPS)
    centers = params.normal(0, 2.5, (k, latent_dim))
    gene_load = params.normal(size=(latent_dim, n_genes)) / np.sqrt(latent_dim)
    marker_load = params.normal(size=(latent_dim, n_markers)) / np.sqrt(latent_dim)
    population_offset = params.normal(0, 0.6, (k, n_markers))

    def flow_readout(z, labels):
        intensity = (
            np.exp(np.tanh(z @ marker_load) * 3 + population_offset[labels]) * 200
        )
        return np.arcsinh(intensity / 150).astype(np.float32)

    # Independent calibration, without evaluation donors or observation noise.
    cal = _rng(seed, 1)
    cal_labels = cal.choice(k, calibration_cells, p=BASE_FREQ)
    cal_z = centers[cal_labels] + cal.normal(0, 0.5, (calibration_cells, latent_dim))
    signal_scale = flow_readout(cal_z, cal_labels).std(0, ddof=1).clip(1e-6)

    metadata, flow_labels, flow_states, shifts, frequencies = [], [], [], [], []
    composition_rng, shift_rng, flow_rng = (_rng(seed, stream) for stream in (2, 3, 4))
    for d in range(n_donors):
        donor = f"D{d:03d}"
        age = float(composition_rng.uniform(25, 90))
        # Small shared shifts provide variation beyond changing mixture weights.
        donor_shift = shift_rng.normal(0, 0.15, latent_dim)
        for t in range(timepoints):
            sid = f"{donor}_T{t}"
            freq = np.clip(BASE_FREQ + AGE_SLOPE * (age - 55) / 10, 0.005, None)
            freq = composition_rng.dirichlet(freq * 200)
            shift = donor_shift + shift_rng.normal(0, 0.10, latent_dim)
            labels = flow_rng.choice(k, n_cells, p=freq)
            z = centers[labels] + shift + flow_rng.normal(0, 0.5, (n_cells, latent_dim))
            metadata.append(
                {
                    "sample_id": sid,
                    "donor_id": donor,
                    "age": round(age, 1),
                    "timepoint": t,
                }
            )
            frequencies.append(freq)
            shifts.append(shift)
            flow_labels.append(labels)
            flow_states.append(flow_readout(z, labels))

    samples = pd.DataFrame(metadata)
    labels = np.concatenate(flow_labels)
    n_total = len(samples) * n_cells
    sample_index = np.repeat(np.arange(len(samples)), n_cells)
    obs = pd.DataFrame(
        {
            "sample_id": samples.sample_id.to_numpy()[sample_index],
            "donor_id": samples.donor_id.to_numpy()[sample_index],
            "population": np.asarray(POPS)[labels],
        },
        index=[f"f{i}" for i in range(n_total)],
    )
    return {
        "seed": int(seed),
        "n_donors": n_donors,
        "timepoints": timepoints,
        "n_cells": n_cells,
        "n_genes": n_genes,
        "n_markers": n_markers,
        "latent_dim": latent_dim,
        "calibration_cells": calibration_cells,
        "samples": samples,
        "frequencies": np.asarray(frequencies),
        "shifts": np.asarray(shifts),
        "centers": centers,
        "gene_load": gene_load,
        "flow_signal": np.vstack(flow_states),
        "flow_obs": obs,
        "signal_scale": signal_scale.astype(np.float32),
        "flow_epsilon": _rng(seed, 5)
        .standard_normal((n_total, n_markers))
        .astype(np.float32),
    }


def sample_rna_counts(rates, count_rng, dispersion_rng, rna_dispersion=0.0):
    """Gamma–Poisson noise: E[counts]=rates, Var[counts]=rates+phi*rates**2.

    phi=0 follows the original Poisson branch exactly. The independent Gamma
    stream does not change population assignments or latent cell states.
    """
    if not np.isfinite(rna_dispersion) or rna_dispersion < 0:
        raise ValueError("rna_dispersion must be finite and nonnegative.")
    noisy_rates = rates
    if rna_dispersion > 0:
        noisy_rates = dispersion_rng.gamma(shape=1 / rna_dispersion,
                                            scale=rates * rna_dispersion)
    return count_rng.poisson(noisy_rates).astype(np.float32)


def make_rna(world, retention=1.0, rna_dispersion=0.0):
    """Independently sample RNA cells using the original population-weight rule.

    Plasmablast weight is multiplied by retention and frequencies renormalized.
    Common uniforms make plasmablast counts nested across depletion levels.
    Counts/latent residuals use separate streams from composition and flow.
    RNA dispersion increases count variance at fixed expected expression/depth.
    """
    if not 0 <= retention <= 1:
        raise ValueError("retention must lie in [0, 1].")
    if not np.isfinite(rna_dispersion) or rna_dispersion < 0:
        raise ValueError("rna_dispersion must be finite and nonnegative.")
    seed, n, p = world["seed"], world["n_cells"], world["n_genes"]
    # The target population is last, so inverse-CDF draws give nested rare cells.
    assert POPS[-1] == "plasmablast"
    label_rng, latent_rng, count_rng = (_rng(seed, stream) for stream in (10, 11, 12))
    dispersion_rng = _rng(seed, 13)
    arrays, observations = [], []
    squared_error = expected_variance = observed_total = expected_total = 0.0
    zero_counts = zero_cells = total_entries = 0
    for i, row in world["samples"].iterrows():
        freq = world["frequencies"][i].copy()
        freq[-1] *= retention
        freq /= freq.sum()
        cdf = freq.cumsum()
        cdf[-1] = 1.0
        labels = np.searchsorted(cdf, label_rng.random(n), side="right")
        z = (
            world["centers"][labels]
            + world["shifts"][i]
            + latent_rng.normal(0, 0.5, (n, world["latent_dim"]))
        )
        rates = np.exp(np.clip(z @ world["gene_load"], -4, 4))
        counts = sample_rna_counts(rates, count_rng, dispersion_rng, rna_dispersion)
        squared_error += float(np.square(counts - rates).sum())
        expected_variance += float((rates + rna_dispersion * rates ** 2).sum())
        observed_total += float(counts.sum(dtype=np.float64))
        expected_total += float(rates.sum())
        zero_counts += int(np.count_nonzero(counts == 0))
        total_entries += counts.size
        totals = counts.sum(1, keepdims=True)
        zero_cells += int(np.count_nonzero(totals == 0))
        values = np.divide(
            counts * 1e4,
            totals,
            out=np.zeros_like(counts),
            where=totals > 0,
        )
        arrays.append(np.log1p(values))
        observations.append(
            pd.DataFrame(
                {
                    "sample_id": row.sample_id,
                    "donor_id": row.donor_id,
                    "population": np.asarray(POPS)[labels],
                }
            )
        )
    obs = pd.concat(observations, ignore_index=True)
    obs.index = [f"r{i}" for i in range(len(obs))]
    rna = ad.AnnData(np.vstack(arrays).astype(np.float32), obs=obs)
    rna.var_names = [f"gene{i}" for i in range(p)]
    rna.uns["log1p"] = {"base": None}
    rna.uns["count_generation"] = {
        "distribution": "poisson" if rna_dispersion == 0 else "gamma_poisson",
        "rna_dispersion": float(rna_dispersion),
        "raw_count_noise_mse": squared_error / total_entries,
        "expected_count_noise_mse": expected_variance / total_entries,
        "mean_raw_count": observed_total / total_entries,
        "expected_mean_raw_count": expected_total / total_entries,
        "zero_fraction": zero_counts / total_entries, "zero_count_cells": zero_cells,
    }
    return rna


def make_flow(world, sigma=0.5):
    """Add independent noise in transformed flow space, relative to signal SD."""
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and nonnegative.")
    values = (
        world["flow_signal"] + sigma * world["signal_scale"] * world["flow_epsilon"]
    )
    flow = ad.AnnData(values.astype(np.float32), obs=world["flow_obs"].copy())
    flow.var_names = [f"CD{i}" for i in range(world["n_markers"])]
    flow.uns["transformation"] = (
        "arcsinh(intensity / 150), then additive Gaussian noise"
    )
    return flow


def population_counts(adata, sample_ids):
    return (
        pd.crosstab(adata.obs.sample_id, adata.obs.population)
        .reindex(
            index=sample_ids,
            columns=POPS,
            fill_value=0,
        )
        .fillna(0)
        .astype(int)
    )


def _sample_means(adata, sample_ids, n_cells):
    # The writer keeps all cells from each sample contiguous and in sample order.
    expected_ids = np.repeat(np.asarray(sample_ids), n_cells)
    if not np.array_equal(adata.obs.sample_id.to_numpy(), expected_ids):
        raise ValueError("Cell rows do not match the declared sample order.")
    return np.asarray(adata.X).reshape(len(sample_ids), n_cells, adata.n_vars).mean(1)


<<<<<<< HEAD
def write_case(
    out_dir,
    world,
    rna,
    flow,
    *,
    sigma,
    retention,
    sweeps,
    val_frac=0.15,
    test_frac=0.15,
):
=======
def write_case(out_dir, world, rna, flow, *, sigma, retention, sweeps,
               val_frac=0.15, test_frac=0.15, rna_dispersion=0.0):
>>>>>>> 15a48bd (Update synthetic benchmark and visualizations)
    """Write a case compatible with PairedData plus sample-mean regression inputs."""
    out = Path(out_dir)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing dataset: {out}")
    if int(world["n_donors"] * min(val_frac, test_frac)) < 1:
        raise ValueError("Need at least one donor in validation and test.")
    n_total = len(world["samples"]) * world["n_cells"]
    assert rna.shape == (n_total, world["n_genes"])
    assert flow.shape == (n_total, world["n_markers"])
    assert not set(rna.obs_names) & set(flow.obs_names)
    assert np.isfinite(rna.X).all() and np.isfinite(flow.X).all()
    sample_ids = world["samples"].sample_id.tolist()
    rna_means = _sample_means(rna, sample_ids, world["n_cells"])
    flow_means = _sample_means(flow, sample_ids, world["n_cells"])

    out.mkdir(parents=True)
    rna.write_h5ad(out / "rna.h5ad", compression="gzip")
    flow.write_h5ad(out / "flow.h5ad", compression="gzip")
    world["samples"].to_csv(out / "samples.csv", index=False)
    split = make_donor_split(
        out / "samples.csv",
        out / "split.json",
        val_frac=val_frac,
        test_frac=test_frac,
        seed=world["seed"],
    )
    sample_split = {sid: name for name, ids in split.items() for sid in ids}
    for values, features, name in (
        (rna_means, rna.var_names, "rna"),
        (flow_means, flow.var_names, "flow"),
    ):
        frame = pd.DataFrame(
            values, index=pd.Index(sample_ids, name="sample_id"), columns=features
        )
        frame.insert(0, "donor_id", world["samples"].donor_id.to_numpy())
        frame.insert(1, "split", [sample_split[s] for s in sample_ids])
        frame.to_csv(out / f"{name}_sample_means.csv")

    count_frames = []
    for name, data in (("rna", rna), ("flow", flow)):
        counts = population_counts(data, sample_ids)
        long = (
            counts.rename_axis(columns="population")
            .stack()
            .rename("n_cells")
            .reset_index()
        )
        long["modality"] = name
        long["frequency"] = long.n_cells / world["n_cells"]
        count_frames.append(long)
    counts = pd.concat(count_frames, ignore_index=True)
    counts.to_csv(out / "population_counts.csv", index=False)

    manifest = {
<<<<<<< HEAD
        "seed": world["seed"],
        "sweeps": list(sweeps),
        "flow_noise_sigma": float(sigma),
        "plasmablast_rna_weight": float(retention),
=======
        "seed": world["seed"], "sweeps": list(sweeps),
        "flow_noise_sigma": float(sigma), "plasmablast_rna_weight": float(retention),
        "rna_dispersion": float(rna_dispersion),
        "rna_noise_definition": "Gamma-Poisson: mean=rate; variance=rate+rna_dispersion*rate**2",
        "rna_count_diagnostics": dict(rna.uns.get("count_generation", {})),
>>>>>>> 15a48bd (Update synthetic benchmark and visualizations)
        "pairing": "sample only; independent RNA and flow cells, no cell pairs",
        "n_donors": world["n_donors"],
        "timepoints": world["timepoints"],
        "n_samples": len(sample_ids),
        "rna_cells_per_sample": world["n_cells"],
        "flow_cells_per_sample": world["n_cells"],
        "n_genes": world["n_genes"],
        "n_markers": world["n_markers"],
        "latent_dim": world["latent_dim"],
        "populations": POPS,
        "base_frequencies": BASE_FREQ.tolist(),
        "age_slopes_per_decade": AGE_SLOPE.tolist(),
        "donor_shift_sd": 0.15,
        "sample_shift_sd": 0.10,
        "within_population_latent_sd": 0.5,
        "dirichlet_concentration": 200,
        "calibration_cells": world["calibration_cells"],
        "flow_signal_scale": world["signal_scale"].tolist(),
        "noise_definition": ("RNA: Gamma-Poisson, variance=rate+rna_dispersion*rate**2; "
                             "flow: sigma * calibration marker SD * N(0,1), after arcsinh"),
        "depletion_definition": "multiply RNA plasmablast probability by weight, then renormalize",
        "split_sample_counts": {name: len(ids) for name, ids in split.items()},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return counts, manifest
