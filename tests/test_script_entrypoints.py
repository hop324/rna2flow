import runpy
import sys
import types
from pathlib import Path

import pytest
import yaml

from rna2flow import data, synthetic


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
ENTRYPOINTS = [
    ("evaluate.py", "--split"),
    ("make_synthetic.py", "--donors"),
    ("prepare_allen.py", "--n-hvg"),
    ("prepare_allen_flow.py", "allen"),
    ("prepare_flow.py", "manifest"),
    ("prepare_rna.py", "input"),
    ("run_trials.py", "--trials"),
    ("train_classifier.py", "--device"),
    ("train_generator.py", "--device"),
    ("transfer_flow_labels.py", "--draws"),
]


@pytest.mark.parametrize(("script", "_"), ENTRYPOINTS)
def test_import_does_not_run_script(script, _, monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [script, "--unexpected-argument"])
    monkeypatch.setitem(sys.modules, "flowio", types.ModuleType("flowio"))
    monkeypatch.setitem(sys.modules, "scanpy", types.ModuleType("scanpy"))

    original_path = sys.path.copy()
    namespace = runpy.run_path(str(SCRIPTS / script))

    assert callable(namespace["main"])
    assert sys.path == original_path
    assert not list(tmp_path.iterdir())
    assert not capsys.readouterr().out


def test_all_scripts_have_entrypoint_coverage():
    assert {script for script, _ in ENTRYPOINTS} == {
        path.name for path in SCRIPTS.glob("*.py")
    }


@pytest.mark.parametrize(("script", "argument"), ENTRYPOINTS)
def test_cli_help(script, argument, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [script, "--help"])
    monkeypatch.setitem(sys.modules, "flowio", types.ModuleType("flowio"))
    monkeypatch.setitem(sys.modules, "scanpy", types.ModuleType("scanpy"))

    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(SCRIPTS / script), run_name="__main__")

    assert exc.value.code == 0
    assert argument in capsys.readouterr().out


def test_synthetic_cli_runs_with_parsed_arguments(monkeypatch, tmp_path, capsys):
    calls = []

    def simulate(out_dir, n_donors, seed):
        calls.append(("simulate", out_dir, n_donors, seed))
        return Path(out_dir)

    def make_split(samples_csv, out_path, seed):
        calls.append(("split", samples_csv, out_path, seed))
        return {"train": ["sample"]}

    monkeypatch.setattr(synthetic, "simulate", simulate)
    monkeypatch.setattr(data, "make_donor_split", make_split)
    monkeypatch.setattr(
        sys,
        "argv",
        ["make_synthetic.py", "--out", str(tmp_path), "--donors", "3", "--seed", "7"],
    )

    runpy.run_path(str(SCRIPTS / "make_synthetic.py"), run_name="__main__")

    assert calls == [
        ("simulate", str(tmp_path), 3, 7),
        ("split", tmp_path / "samples.csv", tmp_path / "split.json", 7),
    ]
    assert "train=1 samples" in capsys.readouterr().out


@pytest.mark.parametrize("count", ["0", "-1"])
def test_trial_count_must_be_positive(count, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["run_trials.py", "--trials", count])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(SCRIPTS / "run_trials.py"), run_name="__main__")
    assert exc.value.code == 2
    assert "--trials must be positive" in capsys.readouterr().err


@pytest.mark.parametrize("collision", ["same-root", "split-in-output"])
def test_trial_path_collisions_fail_before_preparing_data(
    collision, monkeypatch, tmp_path, capsys
):
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"data_dir": "unused", "out_dir": "unused"}))
    data = tmp_path / "data"
    out = data if collision == "same-root" else tmp_path / "out"
    args = [
        "run_trials.py",
        "--config",
        str(config),
        "--trials",
        "1",
        "--data-dir",
        str(data),
        "--out-dir",
        str(out),
    ]
    if collision == "split-in-output":
        args += ["--split-path", str(out / "trials" / "0" / "splits.json")]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(SCRIPTS / "run_trials.py"), run_name="__main__")
    assert exc.value.code == 2
    assert "must not" in capsys.readouterr().err
    assert not data.exists()
    assert not out.exists()
