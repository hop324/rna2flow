"""Check that sweep conditions change the intended factor and preserve pairing."""

import json

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from rna2flow.synthetic import POPS
from rna2flow.synthetic_sweep import make_flow, make_rna, make_world, write_case, sample_rna_counts


def small_world(seed=23):
    return make_world(seed, n_donors=8, timepoints=2, n_cells=64,
                      n_genes=12, n_markers=4, latent_dim=3, calibration_cells=200)


def test_noise_changes_only_the_additive_flow_noise():
    world = small_world()
    zero = make_flow(world, sigma=0)
    half = make_flow(world, sigma=0.5)
    full = make_flow(world, sigma=1)
    np.testing.assert_array_equal(zero.X, world["flow_signal"])
    np.testing.assert_allclose(full.X - zero.X, 2 * (half.X - zero.X), atol=2e-6)
    pd.testing.assert_frame_equal(zero.obs, full.obs)
    np.testing.assert_array_equal(make_world(
        23, n_donors=8, timepoints=2, n_cells=64, n_genes=12,
        n_markers=4, latent_dim=3, calibration_cells=200,
    )["flow_signal"], world["flow_signal"])


def test_depletion_is_nested_and_leaves_flow_unchanged():
    world = small_world()
    original_signal = world["flow_signal"].copy()
    normal = make_rna(world, 1)
    depleted = make_rna(world, 0.2)
    absent = make_rna(world, 0)
    normal_rare = normal.obs.population.to_numpy() == "plasmablast"
    depleted_rare = depleted.obs.population.to_numpy() == "plasmablast"
    assert normal_rare.any()
    assert np.all(~depleted_rare | normal_rare)
    assert not (absent.obs.population == "plasmablast").any()
    assert normal.shape == depleted.shape == absent.shape == (1024, 12)
    np.testing.assert_array_equal(world["flow_signal"], original_signal)
    np.testing.assert_array_equal(make_rna(world, 1).X, normal.X)
    np.testing.assert_allclose(np.expm1(normal.X).sum(1), 1e4, rtol=2e-6)
    assert set(normal.obs.population) <= set(POPS)


def test_count_dispersion_increases_variance_at_fixed_mean():
    rates = np.full(150000, 5.0)
    poisson = sample_rna_counts(rates, np.random.default_rng(1), np.random.default_rng(2), 0)
    noisy = sample_rna_counts(rates, np.random.default_rng(1), np.random.default_rng(2), 0.5)
    np.testing.assert_allclose([poisson.mean(), noisy.mean()], 5, rtol=0.015)
    np.testing.assert_allclose([poisson.var(), noisy.var()], [5, 17.5], rtol=0.03)
    np.testing.assert_array_equal(poisson, np.random.default_rng(1).poisson(rates))


def test_rna_noise_preserves_population_assignments_and_fixed_flow():
    world = small_world()
    flow = make_flow(world, 0)
    baseline = make_rna(world)
    noisy = make_rna(world, rna_dispersion=1)
    pd.testing.assert_frame_equal(baseline.obs, noisy.obs)
    assert not np.array_equal(baseline.X, noisy.X)
    np.testing.assert_array_equal(make_flow(world, 0).X, flow.X)
    np.testing.assert_array_equal(make_rna(world, rna_dispersion=0).X, baseline.X)
    np.testing.assert_array_equal(make_rna(world, rna_dispersion=1).X, noisy.X)
    a, b = baseline.uns["count_generation"], noisy.uns["count_generation"]
    assert a["expected_mean_raw_count"] == b["expected_mean_raw_count"]
    assert b["raw_count_noise_mse"] > a["raw_count_noise_mse"]
    assert b["zero_fraction"] > a["zero_fraction"]
    with pytest.raises(ValueError, match="rna_dispersion"):
        make_rna(world, rna_dispersion=-1)


def test_written_means_pair_samples_and_split_by_donor(tmp_path):
    world = small_world()
    rna, flow = make_rna(world), make_flow(world)
    out = tmp_path / "case"
    write_case(out, world, rna, flow, sigma=0.5, retention=1,
               sweeps=["noise", "depletion"])
    rna_saved, flow_saved = ad.read_h5ad(out / "rna.h5ad"), ad.read_h5ad(out / "flow.h5ad")
    rm = pd.read_csv(out / "rna_sample_means.csv", index_col="sample_id")
    fm = pd.read_csv(out / "flow_sample_means.csv", index_col="sample_id")
    assert rm.index.equals(fm.index)
    assert rm.donor_id.equals(fm.donor_id) and rm.split.equals(fm.split)
    assert not set(rna_saved.obs_names) & set(flow_saved.obs_names)
    for sid in rm.index:
        np.testing.assert_allclose(rm.loc[sid, rna_saved.var_names].to_numpy(dtype=float),
                                   rna_saved.X[rna_saved.obs.sample_id == sid].mean(0), rtol=1e-6)
        np.testing.assert_allclose(fm.loc[sid, flow_saved.var_names].to_numpy(dtype=float),
                                   flow_saved.X[flow_saved.obs.sample_id == sid].mean(0), rtol=1e-6)
    samples = pd.read_csv(out / "samples.csv").set_index("sample_id")
    split = json.loads((out / "split.json").read_text())
    donor_sets = [set(samples.loc[ids, "donor_id"]) for ids in split.values()]
    assert all(donor_sets)
    assert all(not a & b for i, a in enumerate(donor_sets) for b in donor_sets[i + 1:])
    counts = pd.read_csv(out / "population_counts.csv")
    assert counts.groupby(["sample_id", "modality"]).n_cells.sum().eq(64).all()
    with pytest.raises(FileExistsError):
        write_case(out, world, rna, flow, sigma=0.5, retention=1,
                   sweeps=["noise"])
