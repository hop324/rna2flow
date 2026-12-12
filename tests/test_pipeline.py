import json
import os
import subprocess
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from scipy import sparse

from rna2flow.data import PairedData, load_split, make_donor_split
from rna2flow.losses import sample_loss
from rna2flow.models import RNA2Flow
from rna2flow.synthetic import simulate

CFG = {
    "ot": {"eps": 0.1, "rho": 1.0, "iters": 30},
    "train": {
        "rna_cells_per_sample": 64,
        "flow_cells_per_sample": 128,
        "per_pop_weight": 1.0,
    },
}


def test_one_step(tmp_path):
    simulate(
        tmp_path,
        n_donors=6,
        timepoints=1,
        n_genes=50,
        n_markers=6,
        rna_cells=(100, 120),
        flow_cells=(150, 200),
    )
    split = make_donor_split(tmp_path / "samples.csv", tmp_path / "split.json")
    data = PairedData(tmp_path)
    data.standardize_flow(*data.flow_stats(split["train"]))

    model = RNA2Flow(
        len(data.genes), len(data.markers), latent_dim=8, noise_dim=2, hidden=(32,)
    )
    loss = sample_loss(model, data, split["train"][0], CFG)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None for p in model.parameters())


def test_load_split_requires_the_right_trial_format(tmp_path):
    path = tmp_path / "split.json"
    split = {"train": ["a"], "val": ["b"], "test": ["c"]}
    path.write_text(json.dumps(split))
    assert load_split(path) == split
    with pytest.raises(ValueError, match="single-split"):
        load_split(path, 0)
    path.write_text(json.dumps({"0": split, "1": split}))
    assert load_split(path, 1) == split
    with pytest.raises(ValueError, match="must be specified"):
        load_split(path)
    with pytest.raises(ValueError, match="not found"):
        load_split(path, 2)


def test_allen_trials_end_to_end(tmp_path):
    allen = tmp_path / "raw data"
    allen.mkdir()
    rng = np.random.default_rng(42)
    obs, matrices, fractions, events = [], [], [], []
    for i in range(12):
        for day in (1, 2):
            metadata = {
                "sample.sampleKitGuid": f"kit{i}_{day}",
                "subject.subjectGuid": f"donor{i}",
                "sample.visitName": f"Day {day}",
                "sample.subjectAgeAtDraw": 30 + 4 * i,
            }
            obs.extend(
                [{**metadata, "sample.drawYear": 2020, "AIFI_L3": "Naive B cell"}] * 20
            )
            matrices.append(rng.poisson(rng.uniform(0.5, 5, size=80), size=(20, 80)))
            for label in ("Naive B cell", "Effector B cell"):
                fractions.append(
                    {**metadata, "flow.cellType": label, "flow.frac_live_cells": 0.5}
                )
                events.extend(
                    [
                        {
                            **metadata,
                            "flow.cellType": label,
                            "flow.isotype": "IgM",
                            "marker": float(rng.random()),
                        }
                        for _ in range(10)
                    ]
                )
    rna = ad.AnnData(
        sparse.csr_matrix(np.vstack(matrices)),
        obs=pd.DataFrame(obs, index=[f"cell{i}" for i in range(len(obs))]),
    )
    rna_path = allen / "rna custom.h5ad"
    fractions_path = allen / "fractions custom.csv"
    events_path = allen / "events custom.csv"
    rna.write_h5ad(rna_path)
    pd.DataFrame(fractions).to_csv(fractions_path, index=False)
    pd.DataFrame(events).to_csv(events_path, index=False)
    cfg = {
        "data_dir": str(tmp_path / "wrong data"),
        "out_dir": str(tmp_path / "wrong runs"),
        "pop_key": "population",
        "seed": 7,
        "age_bins": [50],
        "model": {"latent_dim": 4, "noise_dim": 2, "hidden": [8], "dropout": 0.0},
        "ot": {"eps": 0.1, "rho": 1.0, "iters": 2},
        "train": {
            "epochs": 1,
            "lr": 0.001,
            "weight_decay": 0.0,
            "samples_per_step": 4,
            "rna_cells_per_sample": 5,
            "flow_cells_per_sample": 5,
            "per_pop_weight": 0.0,
        },
        "classifier": {
            "hidden": [8],
            "dropout": 0.0,
            "epochs": 1,
            "lr": 0.001,
            "cells_per_sample": 5,
            "batch_size": 4,
        },
    }
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg))
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    data_root = tmp_path / "processed data"
    output_root = tmp_path / "model output"
    split_path = tmp_path / "custom split" / "splits.json"
    command = [
        sys.executable,
        str(scripts / "run_trials.py"),
        "--config",
        str(config),
        "--trials",
        "2",
        "--raw-dir",
        str(allen.relative_to(tmp_path)),
        "--rna-file",
        str(rna_path.relative_to(tmp_path)),
        "--flow-fractions",
        str(fractions_path.relative_to(tmp_path)),
        "--flow-events",
        str(events_path.relative_to(tmp_path)),
        "--data-dir",
        str(data_root.relative_to(tmp_path)),
        "--out-dir",
        str(output_root.relative_to(tmp_path)),
        "--split-path",
        str(split_path.relative_to(tmp_path)),
        "--device",
        "cpu",
        "--n-hvg",
        "10",
    ]
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMBA_NUM_THREADS": "1",
    }
    result = subprocess.run(
        command, cwd=tmp_path, env=env, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr

    splits = json.loads(split_path.read_text())
    assert set(splits) == {"0", "1"}
    assert splits["0"] != splits["1"]
    for i in range(2):
        split = splits[str(i)]
        assert all(split[name] for name in ("train", "val", "test"))
        groups = [set(split[name]) for name in ("train", "val", "test")]
        assert len(set.union(*groups)) == sum(map(len, groups)) == 24
        data_dir = data_root / "trials" / str(i)
        processed = ad.read_h5ad(data_dir / "rna.h5ad")
        donor_groups = []
        for name, ids in split.items():
            assert set(
                processed.obs.loc[processed.obs["split"] == name, "sample_id"]
            ) == set(ids)
            donor_groups.append(
                set(processed.obs.loc[processed.obs["split"] == name, "donor_id"])
            )
        assert len(set.union(*donor_groups)) == sum(map(len, donor_groups)) == 12
        assert (data_dir / "hvg_genes.json").is_file()
        assert not (data_dir / "split.json").exists()
        output = output_root / "trials" / str(i)
        trial_cfg = yaml.safe_load((output / "config.yaml").read_text())
        assert load_split(trial_cfg["split_path"], trial_cfg["trial"]) == split
        assert (output / "generator.pt").is_file()
        assert (output / "classifier.pt").is_file()
        assert (output / "eval_test.json").is_file()
        assert set(pd.read_csv(output / "predictions_test.csv").sample_id) == set(
            split["test"]
        )

    override_cfg = {
        **trial_cfg,
        "data_dir": "invalid",
        "out_dir": "invalid",
        "split_path": "invalid",
    }
    override_config = tmp_path / "overrides.yaml"
    override_config.write_text(yaml.safe_dump(override_cfg))
    for script in ("train_generator.py", "train_classifier.py", "evaluate.py"):
        override_command = [
            sys.executable,
            str(scripts / script),
            "--config",
            str(override_config),
            "--data-dir",
            str(data_dir),
            "--out-dir",
            str(output),
            "--split-path",
            str(split_path),
            "--device",
            "cpu",
        ]
        check = subprocess.run(
            override_command,
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert check.returncode == 0, check.stdout + check.stderr

    repeat = subprocess.run(
        command, cwd=tmp_path, env=env, capture_output=True, text=True, check=False
    )
    assert repeat.returncode != 0
    assert "Trial output already exists" in repeat.stderr

    for source, name in (
        (rna_path, "sound_life_b_plasma.h5ad"),
        (fractions_path, "sound-life_bcell_population_fractions.csv"),
        (events_path, "sound-life_bcell_labeled-events.csv"),
    ):
        os.link(source, allen / name)
    legacy_data = tmp_path / "legacy"
    for script, extra in (
        ("prepare_allen.py", ["--n-hvg", "10"]),
        ("prepare_allen_flow.py", ["allen"]),
    ):
        legacy = subprocess.run(
            [
                sys.executable,
                str(scripts / script),
                *extra,
                "--raw-dir",
                str(allen),
                "--out-dir",
                str(legacy_data),
            ],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert legacy.returncode == 0, legacy.stdout + legacy.stderr
    assert (legacy_data / "flow.h5ad").is_file()
