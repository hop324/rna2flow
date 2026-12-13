import json
import os
import runpy
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch
import yaml

gudhi = pytest.importorskip("gudhi")
pytest.importorskip("ot")
from gudhi.weighted_rips_complex import WeightedRipsComplex  # noqa: E402
from scipy.spatial.distance import cdist  # noqa: E402

from rna2flow.topology import compare_sample, diagram_distance, h0_diagram  # noqa: E402
from rna2flow.models import RNA2Flow  # noqa: E402


def test_h0_matches_gudhi():
    rng = np.random.default_rng(0)
    X, w = rng.normal(size=(150, 5)), rng.uniform(0, 1, 150)
    st = WeightedRipsComplex(
        distance_matrix=cdist(X, X), weights=w
    ).create_simplex_tree(max_dimension=1)
    st.compute_persistence()
    ref = st.persistence_intervals_in_dimension(0)
    ref = ref[np.isfinite(ref[:, 1])]
    assert diagram_distance(ref, h0_diagram(X, w)) < 1e-9


def test_missing_cluster_exceeds_floor():
    rng = np.random.default_rng(1)
    centers = rng.normal(0, 4, (3, 4))

    def cloud(n, p):
        return centers[rng.choice(3, n, p=p)] + rng.normal(0, 0.3, (n, 4))

    real = cloud(1200, [0.45, 0.45, 0.1])
    gen = cloud(600, [0.5, 0.5, 0.0])
    res = compare_sample(real, gen, n_cells=300, n_repeats=3, top_k=3, max_dim=0)
    assert {"gen", "floor"} <= res.keys()
    assert res["gen"]["H0_top"] > res["floor"]["H0_top"]


def test_topology_cli_processes_trials_and_prevents_overwrite(tmp_path):
    data_root = tmp_path / "processed"
    out_root = tmp_path / "output"
    split_path = tmp_path / "custom split.json"
    split_path.write_text(
        json.dumps(
            {str(i): {"train": [], "val": [], "test": ["a", "b"]} for i in range(2)}
        )
    )
    rng = np.random.default_rng(42)
    obs = pd.DataFrame(
        {"sample_id": ["a"] * 12 + ["b"] * 12, "donor_id": ["d1"] * 12 + ["d2"] * 12},
        index=[f"cell{i}" for i in range(24)],
    )
    model_cfg = {"latent_dim": 3, "noise_dim": 2, "hidden": [4], "dropout": 0.0}
    for i in range(2):
        data_dir = data_root / "trials" / str(i)
        out_dir = out_root / "trials" / str(i)
        data_dir.mkdir(parents=True)
        out_dir.mkdir(parents=True)
        for name, features in (("rna", ["g1", "g2"]), ("flow", ["m1", "m2"])):
            ad.AnnData(
                rng.normal(size=(24, 2)).astype(np.float32),
                obs=obs.copy(),
                var=pd.DataFrame(index=features),
            ).write_h5ad(data_dir / f"{name}.h5ad")
        model = RNA2Flow(2, 2, **model_cfg)
        torch.save(
            {
                "genes": ["g1", "g2"],
                "markers": ["m1", "m2"],
                "cfg": {"model": model_cfg},
                "model": model.state_dict(),
            },
            out_dir / "generator.pt",
        )
        torch.save(
            {"mean": torch.zeros(2), "std": torch.ones(2)}, out_dir / "flow_stats.pt"
        )
        (out_dir / "config.yaml").write_text(yaml.safe_dump({"trial": i}))
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump({"data_dir": str(data_root), "out_dir": str(out_root)})
    )
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_topology.py"
    command = [
        sys.executable,
        str(script),
        "--config",
        str(config),
        "--all-trials",
        "--split-path",
        str(split_path),
        "--device",
        "cpu",
        "--n-cells",
        "8",
        "--n-repeats",
        "2",
        "--max-dim",
        "0",
    ]
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    result = subprocess.run(command, capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    for i in range(2):
        output = out_root / "trials" / str(i) / "topology"
        assert (output / "topology_results.csv").is_file()
        assert (output / "diagrams_a.png").is_file()
        assert (output / "generated_b.npy").is_file()
    summary = out_root / "trials" / "topology_all_trials.csv"
    table = pd.read_csv(summary)
    assert set(table.trial) == {0, 1}
    assert set(table.sample_id) == {"a", "b"}
    assert set(table.comparison) == {"gen", "floor", "other_donor"}
    original = summary.read_bytes()
    rerun = subprocess.run(command, capture_output=True, text=True, env=env)
    assert rerun.returncode != 0
    assert "Topology summary already exists" in rerun.stderr
    assert summary.read_bytes() == original


def test_trial_preflight_rejects_partial_topology_output(tmp_path):
    data = tmp_path / "data"
    out = tmp_path / "output"
    data_trial = data / "trials" / "0"
    out_trial = out / "trials" / "0"
    data_trial.mkdir(parents=True)
    out_trial.mkdir(parents=True)
    split = data / "trials" / "split.json"
    split.write_text(json.dumps({"0": {"train": [], "val": [], "test": ["a"]}}))
    for path in (
        data_trial / "rna.h5ad",
        data_trial / "flow.h5ad",
        out_trial / "generator.pt",
        out_trial / "flow_stats.pt",
    ):
        path.touch()
    (out_trial / "config.yaml").write_text("trial: 0\n")
    partial = out_trial / "topology"
    partial.mkdir()
    (partial / "generated_a.npy").write_bytes(b"partial")
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_topology.py"
    trial_configs = runpy.run_path(str(script))["trial_configs"]
    with pytest.raises(FileExistsError, match="Topology output already exists"):
        trial_configs(
            Namespace(split_path=None), {"data_dir": str(data), "out_dir": str(out)}
        )
    assert (partial / "generated_a.npy").read_bytes() == b"partial"
