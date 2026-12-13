"""Direct-cloud baseline, sample pairing, donor weighting, and saved-run tests."""

from copy import deepcopy
import json
import shutil
from types import SimpleNamespace

import anndata as ad
import h5py
import joblib
import numpy as np
import pandas as pd
import pytest
import torch

from rna2flow.benchmark import (
    DEFAULT_CONFIG, BenchmarkData, donor_average, fit_linear_uot,
    ensure_population_clouds, load_model, load_saved_run, predict_cloud,
    run_benchmark, score_model, train_generator,
)
from rna2flow.models import PCALinearFlow
from rna2flow.synthetic_sweep import make_flow, make_rna, make_world, write_case
from rna2flow.uot import sinkhorn_divergence


def config():
    cfg = deepcopy(DEFAULT_CONFIG)
    cfg["linear_uot"].update(n_components=[2], l2=[1e-3], epochs=2, patience=2)
    cfg["model"] = {"latent_dim": 3, "noise_dim": 2, "hidden": [8], "dropout": 0.0}
    cfg["ot"]["iters"] = 5
    cfg["train"].update(epochs=2, patience=2, rna_cells_per_sample=8, flow_cells_per_sample=10)
    cfg["evaluation"].update(validation_draws=1, validation_cells=16, draws=2,
                              cells_per_sample=16, iters=10)
    return cfg


def make_data(root, n_cells=24):
    world = make_world(9, n_donors=10, n_cells=n_cells, n_genes=12, n_markers=3,
                      latent_dim=3, calibration_cells=100)
    folder = root / "rna_noise/normal"
    write_case(folder, world, make_rna(world), make_flow(world, 0),
               sigma=0, retention=1, sweeps=["rna_noise"])
    return folder


def test_ot_distinguishes_clouds_with_the_same_mean():
    spread = torch.tensor([[-2., 0.], [-1., 0.], [1., 0.], [2., 0.]])
    collapsed = torch.zeros_like(spread)
    assert torch.equal(spread.mean(0), collapsed.mean(0))
    assert abs(float(sinkhorn_divergence(spread, spread))) < 1e-6
    assert float(sinkhorn_divergence(collapsed, spread)) > 0.1


def test_metric_keeps_sample_pairing_and_weights_donors_equally():
    cloud_a = torch.tensor([[-3., -1.], [-3., 1.], [-2., -1.], [-2., 1.]])
    cloud_b = cloud_a + 6
    rna = {"a": cloud_a, "b": cloud_b}
    flow = dict(rna)
    paired = SimpleNamespace(rna_cells=lambda s: (rna[s], None),
                             flow_cells=lambda s: (flow[s], None), donor=lambda s: s)
    data = SimpleNamespace(paired=paired, ids=["a", "b"], position={"a": 0, "b": 1}, prepare=lambda _: None)
    model = PCALinearFlow(2, 2, 2)
    with torch.no_grad():
        model.components.copy_(torch.eye(2))
        model.linear.weight.copy_(torch.eye(2))
        model.linear.bias.zero_()
    cfg = config()
    cfg["evaluation"]["iters"] = 100
    correct, _ = score_model(model, data, data.ids, cfg)
    flow.update(a=cloud_b, b=cloud_a)
    wrong, _ = score_model(model, data, data.ids, cfg)
    assert abs(donor_average(correct)["uot"]) < 1e-5
    assert donor_average(wrong)["uot"] > 0.1
    unequal = pd.DataFrame({"sample_id": ["a", "a", "b", "c"],
                            "donor_id": ["D1", "D1", "D1", "D2"],
                            "uot": [0., 2., 3., 10.]})
    # Average the two draws of a (1), then D1's samples (2), then donors (6).
    assert donor_average(unequal)["uot"] == 6


def test_pca_and_direct_linear_training_do_not_use_test_values(tmp_path):
    source = make_data(tmp_path / "data")
    original, changed = BenchmarkData(source), BenchmarkData(source)
    for sid in changed.split["test"]:
        changed.paired._rna[sid]["X"] += 1000
        changed.paired._flow[sid]["X"] -= 1000
    a = fit_linear_uot(original, config(), tmp_path / "a")
    b = fit_linear_uot(changed, config(), tmp_path / "b")
    for key, value in a.state_dict().items():
        torch.testing.assert_close(value, b.state_dict()[key], rtol=1e-6, atol=1e-6)
    projection = joblib.load(tmp_path / "a/pca.joblib")
    assert projection["training_sample_ids"] == original.split["train"]
    sid = original.ids[0]
    ix = torch.arange(16)
    first = predict_cloud(a, original, sid, ix, 1)
    torch.testing.assert_close(first, predict_cloud(a, original, sid, ix, 99), rtol=0, atol=0)
    loaded = load_model(tmp_path / "a/generator.pt")
    torch.testing.assert_close(first, predict_cloud(loaded, original, sid, ix, 1))
    x = torch.randn(5, 12)
    y = torch.randn(5, 12)
    torch.testing.assert_close(a(0.3 * x + 0.7 * y), 0.3 * a(x) + 0.7 * a(y), rtol=1e-5, atol=1e-5)
    history = pd.read_csv(tmp_path / "a/training_history.csv")
    np.testing.assert_allclose(history.train_objective, history.train_uot + history.train_l2_penalty)
    assert (history.train_l2_penalty > 0).all()


def test_loader_ignores_newer_null_analysis_metadata(tmp_path):
    source = make_data(tmp_path / "data")
    with h5py.File(source / "rna.h5ad", "r+") as handle:
        null = handle.require_group("uns/log1p").create_dataset("base", dtype="float32")
        null.attrs["encoding-type"] = "null"
        null.attrs["encoding-version"] = "0.1.0"
    data = BenchmarkData(source)
    assert len(data.ids) == 10


def test_full_run_saves_clouds_reuses_control_and_resumes(tmp_path):
    root, output = tmp_path / "data", tmp_path / "runs"
    source = make_data(root)
    shutil.copytree(source, root / "depletion/normal")
    pd.DataFrame([
        {"case_id": "rna_noise/normal", "relative_path": "rna_noise/normal", "sweep": "rna_noise", "weight": 1, "rna_dispersion": 0},
        {"case_id": "depletion/normal", "relative_path": "depletion/normal", "sweep": "depletion", "weight": 1, "rna_dispersion": 0},
    ]).to_csv(root / "sweep_index.csv", index=False)
    cfg = config()
    results = run_benchmark(root, output, cfg)
    assert len(results) == 2 * 3 * 2
    assert set(results.model) == {"training_flow", "pca_linear_uot", "rna2flow"}
    assert np.isfinite(results.uot).all()
    assert not any("mse" in column for column in results.columns)
    assert (output / "depletion/normal/linear_uot/reference.json").exists()
    assert not (output / "depletion/normal/linear_uot/generator.pt").exists()
    folder = output / "rna_noise/normal"
    clouds = ad.read_h5ad(folder / "cell_clouds.h5ad")
    assert set(clouds.obs.model) == {"training_flow", "real_flow", "pca_linear_uot", "rna2flow"}
    assert set(clouds.obs.split) == {"val", "test"} and clouds.n_vars == 3
    rows = pd.read_csv(folder / "predictions.csv")
    saved = json.loads((folder / "metrics.json").read_text())
    original_files = {name: (folder / name).read_bytes() for name in
                      ["cell_clouds.h5ad", "predictions.csv", "metrics.json"]}
    full_clouds = ensure_population_clouds(source, folder, cfg)
    # Population diagnostics use every cell; global evaluation still uses 16.
    assert full_clouds.obs.groupby(["model", "sample_id", "draw"], observed=True).size().eq(24).all()
    assert clouds.obs.groupby(["model", "sample_id", "draw"], observed=True).size().eq(16).all()
    for name, contents in original_files.items():
        assert (folder / name).read_bytes() == contents
    alias_clouds = ensure_population_clouds(root / "depletion/normal", output / "depletion/normal", cfg)
    np.testing.assert_array_equal(full_clouds.X, alias_clouds.X)
    pd.testing.assert_frame_equal(full_clouds.obs, alias_clouds.obs)
    for model in results.model.unique():
        for split in ["val", "test"]:
            subset = rows[(rows.model == model) & (rows.split == split)]
            assert donor_average(subset)["uot"] == pytest.approx(saved["metrics"][model][split]["uot"])
    checkpoint = folder / "rna2flow/generator.pt"
    modified = checkpoint.stat().st_mtime_ns
    run_benchmark(root, output, cfg)
    assert checkpoint.stat().st_mtime_ns == modified
    before = {p.relative_to(output): p.stat().st_mtime_ns for p in output.rglob("*") if p.is_file()}
    # This run's recorded settings deliberately differ from current defaults.
    assert cfg != DEFAULT_CONFIG
    saved_run = load_saved_run(output)
    assert saved_run["config"] == cfg
    assert len(saved_run["cases"]) == 2
    pd.testing.assert_frame_equal(saved_run["results"], pd.read_csv(output / "results.csv"))
    after = {p.relative_to(output): p.stat().st_mtime_ns for p in output.rglob("*") if p.is_file()}
    assert before == after
    altered = deepcopy(cfg)
    altered["train"]["epochs"] += 1
    with pytest.raises(ValueError, match="settings differ"):
        run_benchmark(root, output, altered)


def test_plot_only_loading_does_not_create_a_missing_run(tmp_path):
    folder = tmp_path / "missing"
    with pytest.raises(FileNotFoundError, match="enable training"):
        load_saved_run(folder)
    assert not folder.exists()


def test_population_clouds_use_all_2000_cells_cache_and_invalidate(tmp_path, monkeypatch):
    source = make_data(tmp_path / "data", n_cells=2000)
    folder, cfg = tmp_path / "run", config()
    data = BenchmarkData(source)
    fit_linear_uot(data, cfg, folder / "linear_uot")
    train_generator(data, cfg, folder / "rna2flow")
    before = {p: p.stat().st_mtime_ns for p in folder.rglob("*") if p.is_file()}
    clouds = ensure_population_clouds(source, folder, cfg)
    assert set(clouds.obs.sample_id) == set(data.split["test"])
    assert set(clouds.obs.split) == {"test"}
    assert clouds.obs.groupby(["model", "sample_id", "draw"], observed=True).size().eq(2000).all()
    sid = data.split["test"][0]
    base_mask = (clouds.obs.sample_id == sid) & (clouds.obs.model == "pca_linear_uot")
    first = clouds[base_mask & (clouds.obs.draw == 0)]
    np.testing.assert_array_equal(first.obs.input_cell_index.to_numpy(), np.arange(2000))
    model = load_model(folder / "linear_uot/generator.pt")
    expected = predict_cloud(model, data, sid, torch.arange(2000), 0).numpy() * data.flow_std + data.flow_mean
    np.testing.assert_allclose(first.X, expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(first.X, clouds.X[base_mask & (clouds.obs.draw == 1)])
    neural = (clouds.obs.sample_id == sid) & (clouds.obs.model == "rna2flow")
    assert not np.array_equal(clouds.X[neural & (clouds.obs.draw == 0)],
                              clouds.X[neural & (clouds.obs.draw == 1)])
    for p, modified in before.items():
        assert p.stat().st_mtime_ns == modified
    cache_path = folder / "population_cell_clouds.h5ad"
    cached_time = cache_path.stat().st_mtime_ns
    import rna2flow.benchmark as module
    with monkeypatch.context() as patch:
        def forbidden(*args, **kwargs):
            raise AssertionError("Cache reuse must not regenerate predictions")
        patch.setattr(module, "BenchmarkData", forbidden)
        altered_global_eval = deepcopy(cfg)
        altered_global_eval["evaluation"]["cells_per_sample"] = 8
        cached = ensure_population_clouds(source, folder, altered_global_eval)
        np.testing.assert_array_equal(cached.X, clouds.X)
        assert cache_path.stat().st_mtime_ns == cached_time
    checkpoint_path = folder / "linear_uot/generator.pt"
    checkpoint = torch.load(checkpoint_path, weights_only=False)
    checkpoint["model"]["linear.bias"] += 1
    torch.save(checkpoint, checkpoint_path)
    refreshed = ensure_population_clouds(source, folder, cfg)
    assert refreshed.uns["population_signature"] != clouds.uns["population_signature"]
    assert not np.array_equal(refreshed.X[base_mask], clouds.X[base_mask])


def test_default_training_budget_and_global_evaluation_are_separate():
    for policy in ["train", "linear_uot"]:
        assert DEFAULT_CONFIG[policy]["epochs"] == 200
        assert DEFAULT_CONFIG[policy]["patience"] == 25
    assert DEFAULT_CONFIG["train"]["rna_cells_per_sample"] == 512
    assert DEFAULT_CONFIG["train"]["flow_cells_per_sample"] == 512
    assert DEFAULT_CONFIG["evaluation"]["cells_per_sample"] == 512
