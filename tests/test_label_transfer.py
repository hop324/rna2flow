import json
import runpy
import shutil
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from rna2flow.label_transfer import transport_class_mass
from rna2flow.models import RNA2Flow
from rna2flow.uot import kept_mass


def test_class_mass_matches_transport_marginal_and_respects_labels():
    generated = torch.tensor([[0.0], [3.0], [20.0]])
    flow = torch.tensor([[0.0], [3.0]])
    cfg = {"eps": 0.1, "rho": 1.0, "iters": 100}
    classes = torch.tensor([0, 1])
    mass = transport_class_mass(generated, flow, classes, 3, cfg)
    expected, _ = kept_mass(generated, flow, **cfg)

    torch.testing.assert_close(mass.sum(1), expected.double(), rtol=1e-5, atol=1e-7)
    assert mass[0, 0] > mass[0, 1]
    assert mass[1, 1] > mass[1, 0]
    assert mass[2].sum() < mass[0].sum() * 0.01
    assert torch.all(mass[:, 2] == 0)
    swapped = transport_class_mass(generated, flow, 1 - classes, 3, cfg)
    torch.testing.assert_close(swapped[:, :2], mass[:, [1, 0]])


@pytest.fixture
def transfer_data(tmp_path):
    data = tmp_path / "data"
    out = tmp_path / "out"
    data.mkdir()
    out.mkdir()
    rna = ad.AnnData(
        np.array([[0, 1], [1, 0], [2, 1], [1, 2]], dtype=np.float32),
        obs=pd.DataFrame(
            {"sample_id": ["a", "a", "b", "b"], "donor_id": ["d1", "d1", "d2", "d2"]},
            index=["r0", "r1", "r2", "r3"],
        ),
    )
    rna.var_names = ["g0", "g1"]
    flow = ad.AnnData(
        np.array([[0, 1], [1, 0], [2, 1]], dtype=np.float32),
        obs=pd.DataFrame(
            {"sample_id": ["a", "a", "b"], "population": ["T", "B", "B"]},
            index=["f0", "f1", "f2"],
        ),
    )
    flow.var_names = ["m0", "m1"]
    rna.write_h5ad(data / "rna.h5ad")
    flow.write_h5ad(data / "flow.h5ad")
    split = data / "split.json"
    split.write_text(json.dumps({"train": [], "val": [], "test": ["a", "b"]}))
    cfg = {
        "data_dir": str(data),
        "split_path": str(split),
        "out_dir": str(out),
        "pop_key": "population",
        "seed": 123,
        "model": {"latent_dim": 2, "noise_dim": 1, "hidden": [4], "dropout": 0.0},
        "ot": {"eps": 0.2, "rho": 1.0, "iters": 20},
    }
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg))
    torch.manual_seed(4)
    model = RNA2Flow(2, 2, **cfg["model"])
    torch.save(
        {
            "model": model.state_dict(),
            "cfg": cfg,
            "genes": list(rna.var_names),
            "markers": list(flow.var_names),
        },
        out / "generator.pt",
    )
    torch.save({"mean": torch.zeros(2), "std": torch.ones(2)}, out / "flow_stats.pt")
    return config, out


def test_cli_transfers_per_sample_and_is_reproducible(transfer_data, monkeypatch):
    config, out = transfer_data
    cfg = yaml.safe_load(config.read_text())
    split_path = cfg["split_path"]
    data_dir = cfg["data_dir"]
    cfg.update(
        data_dir="missing-data", split_path="missing-split", out_dir="missing-output"
    )
    config.write_text(yaml.safe_dump(cfg))
    script = Path(__file__).resolve().parents[1] / "scripts" / "transfer_flow_labels.py"
    outputs = [out / "first.csv", out / "second.csv"]
    for output in outputs:
        monkeypatch.setattr(
            sys,
            "argv",
            [
                str(script),
                "--config",
                str(config),
                "--data-dir",
                data_dir,
                "--split-path",
                split_path,
                "--out-dir",
                str(out),
                "--device",
                "cpu",
                "--draws",
                "2",
                "--batch-size",
                "1",
                "--output",
                str(output),
            ],
        )
        runpy.run_path(str(script), run_name="__main__")

    result = pd.read_csv(outputs[0])
    pd.testing.assert_frame_equal(result, pd.read_csv(outputs[1]))
    assert set(result.cell_id) == {"r0", "r1", "r2", "r3"}
    assert set(result.flow_class) == {"B", "T"}
    assert len(result) == 8
    np.testing.assert_allclose(result.groupby("cell_id").class_weight.sum(), 1)
    np.testing.assert_allclose(
        result.groupby("cell_id").class_mass.sum(),
        result.groupby("cell_id").relative_mass.first(),
    )
    assert (
        result.loc[(result.sample_id == "b") & (result.flow_class == "T"), "class_mass"]
        == 0
    ).all()
    assert set(result.loc[result.sample_id == "b", "donor_id"]) == {"d2"}


def test_cli_rejects_mismatched_features(transfer_data, monkeypatch):
    config, out = transfer_data
    checkpoint = torch.load(out / "generator.pt", weights_only=False)
    checkpoint["genes"] = checkpoint["genes"][::-1]
    torch.save(checkpoint, out / "generator.pt")
    script = Path(__file__).resolve().parents[1] / "scripts" / "transfer_flow_labels.py"
    monkeypatch.setattr(
        sys, "argv", [str(script), "--config", str(config), "--device", "cpu"]
    )
    with pytest.raises(ValueError, match="do not match"):
        runpy.run_path(str(script), run_name="__main__")
    assert not (out / "rna_flow_class_weights_test.csv").exists()


def test_cli_rejects_missing_flow_labels(transfer_data, monkeypatch):
    config, out = transfer_data
    flow_path = config.parent / "data" / "flow.h5ad"
    flow = ad.read_h5ad(flow_path)
    flow.obs["population"] = flow.obs["population"].astype(object)
    flow.obs.iloc[0, flow.obs.columns.get_loc("population")] = None
    flow.write_h5ad(flow_path)
    script = Path(__file__).resolve().parents[1] / "scripts" / "transfer_flow_labels.py"
    monkeypatch.setattr(
        sys, "argv", [str(script), "--config", str(config), "--device", "cpu"]
    )
    with pytest.raises(ValueError, match="missing cell-type labels"):
        runpy.run_path(str(script), run_name="__main__")
    assert not (out / "rna_flow_class_weights_test.csv").exists()


@pytest.fixture
def trial_data(transfer_data, tmp_path):
    config, single_out = transfer_data
    base = yaml.safe_load(config.read_text())
    source_data = Path(base["data_dir"])
    data_root = tmp_path / "processed"
    out_root = tmp_path / "results"
    split_file = data_root / "trials" / "split.json"
    splits = {}
    for trial in range(2):
        trial_data = data_root / "trials" / str(trial)
        trial_out = out_root / "trials" / str(trial)
        shutil.copytree(source_data, trial_data)
        shutil.copytree(single_out, trial_out)
        flow = ad.read_h5ad(trial_data / "flow.h5ad")
        flow.obs["flow_label_raw"] = [
            f"raw-{trial}-T",
            f"raw-{trial}-B",
            f"raw-{trial}-B",
        ]
        if trial == 1:
            flow.obs["trial_population"] = ["trial-T", "trial-B", "trial-B"]
        flow.write_h5ad(trial_data / "flow.h5ad")
        trial_cfg = {
            **base,
            "data_dir": "old-machine-data",
            "out_dir": "old-machine-results",
            "split_path": "old-machine-split",
            "seed": 123 + trial,
            "trial": trial,
            "pop_key": "population" if trial == 0 else "trial_population",
        }
        (trial_out / "config.yaml").write_text(yaml.safe_dump(trial_cfg))
        splits[str(trial)] = {"train": ["a"], "val": [], "test": ["b"]}
    split_file.write_text(json.dumps(splits))
    base.update(data_dir=str(data_root), out_dir=str(out_root), split_path="unused")
    config.write_text(yaml.safe_dump(base))
    return config, data_root, out_root


def test_cli_processes_all_trials_with_configured_flow_labels(trial_data, monkeypatch):
    config, _, out_root = trial_data
    script = Path(__file__).resolve().parents[1] / "scripts" / "transfer_flow_labels.py"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script),
            "--config",
            str(config),
            "--all-trials",
            "--device",
            "cpu",
            "--draws",
            "2",
        ],
    )
    runpy.run_path(str(script), run_name="__main__")
    for trial in range(2):
        result = pd.read_csv(
            out_root / "trials" / str(trial) / "rna_flow_class_weights_all.csv"
        )
        assert set(result.sample_id) == {"a", "b"}
        t_label, b_label = ("T", "B") if trial == 0 else ("trial-T", "trial-B")
        assert set(result.flow_class) == {t_label, b_label}
        assert set(result.cell_id) == {"r0", "r1", "r2", "r3"}
        np.testing.assert_allclose(result.groupby("cell_id").class_weight.sum(), 1)
        assert (
            result.loc[
                (result.sample_id == "b") & (result.flow_class == t_label),
                "class_mass",
            ]
            == 0
        ).all()


def test_all_trials_preflights_missing_inputs(trial_data, monkeypatch):
    config, _, out_root = trial_data
    (out_root / "trials" / "1" / "generator.pt").unlink()
    script = Path(__file__).resolve().parents[1] / "scripts" / "transfer_flow_labels.py"
    monkeypatch.setattr(
        sys,
        "argv",
        [str(script), "--config", str(config), "--all-trials", "--device", "cpu"],
    )
    with pytest.raises(FileNotFoundError, match="Trial 1 input not found"):
        runpy.run_path(str(script), run_name="__main__")
    assert not (out_root / "trials" / "0" / "rna_flow_class_weights_all.csv").exists()


def test_all_trials_rejects_samples_missing_from_split(trial_data, monkeypatch):
    config, data_root, out_root = trial_data
    path = data_root / "trials" / "split.json"
    splits = json.loads(path.read_text())
    splits["0"]["test"] = []
    path.write_text(json.dumps(splits))
    script = Path(__file__).resolve().parents[1] / "scripts" / "transfer_flow_labels.py"
    monkeypatch.setattr(
        sys,
        "argv",
        [str(script), "--config", str(config), "--all-trials", "--device", "cpu"],
    )
    with pytest.raises(ValueError, match="Samples absent from trial split"):
        runpy.run_path(str(script), run_name="__main__")
    assert not (out_root / "trials" / "0" / "rna_flow_class_weights_all.csv").exists()


def test_all_trials_label_key_override(trial_data, monkeypatch):
    config, _, out_root = trial_data
    script = Path(__file__).resolve().parents[1] / "scripts" / "transfer_flow_labels.py"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script),
            "--config",
            str(config),
            "--all-trials",
            "--device",
            "cpu",
            "--draws",
            "1",
            "--label-key",
            "flow_label_raw",
        ],
    )
    runpy.run_path(str(script), run_name="__main__")
    for trial in range(2):
        result = pd.read_csv(
            out_root / "trials" / str(trial) / "rna_flow_class_weights_all.csv"
        )
        assert set(result.flow_class) == {f"raw-{trial}-T", f"raw-{trial}-B"}
