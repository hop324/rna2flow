import argparse
import json
import os
import runpy
import subprocess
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
    ("run_topology.py", "--all-trials"),
    ("run_trials.py", "--trials"),
    ("train_classifier.py", "--device"),
    ("train_generator.py", "--device"),
    ("transfer_flow_labels.py", "--draws"),
]


@pytest.mark.parametrize(("script", "_"), ENTRYPOINTS)
def test_import_does_not_run_script(script, _, monkeypatch, tmp_path, capsys):
    if script == "run_topology.py":
        pytest.importorskip("gudhi")
        pytest.importorskip("ot")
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
    if script == "run_topology.py":
        pytest.importorskip("gudhi")
        pytest.importorskip("ot")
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


@pytest.mark.parametrize(
    ("script", "extra"),
    [
        ("prepare_allen.py", []),
        ("prepare_allen_flow.py", ["allen"]),
        ("run_trials.py", ["--trials", "1"]),
    ],
)
@pytest.mark.parametrize("option", ["--raw-dir", "--allen-dir"])
def test_raw_directory_option_and_compatibility_alias(
    script, extra, option, monkeypatch, tmp_path
):
    original = argparse.ArgumentParser.parse_args

    def check_args(parser, *args, **kwargs):
        parsed = original(parser, *args, **kwargs)
        assert parsed.raw_dir == str(tmp_path)
        raise SystemExit(0)

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", check_args)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "argv", [script, *extra, option, str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(SCRIPTS / script), run_name="__main__")
    assert exc.value.code == 0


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


def test_shell_starts_docker_with_overridden_paths(monkeypatch, tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    docker = bin_dir / "docker"
    docker.write_text(
        "#!/usr/bin/env python3\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n"
    )
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    raw = tmp_path / "raw data"
    raw.mkdir()
    data = tmp_path / "processed data"
    out = tmp_path / "output data"
    split = tmp_path / "splits" / "split.json"
    config = tmp_path / "config.yaml"
    config.write_text("{}")
    shell = SCRIPTS.parent / "shells" / "run_trials.sh"
    command = [
        str(shell),
        "--trials",
        "2",
        f"--raw-dir={raw.name}",
        "--data-dir",
        data.name,
        "--out-dir",
        out.name,
        "--split-path",
        str(split.relative_to(tmp_path)),
        "--config",
        config.name,
    ]
    result = subprocess.run(
        command, cwd=tmp_path, check=True, capture_output=True, text=True
    )
    args = json.loads(result.stdout)
    assert args[0] == "run"
    assert args[args.index("--user") + 1] == f"{os.getuid()}:{os.getgid()}"
    volumes = [args[i + 1] for i, value in enumerate(args) if value == "--volume"]
    assert f"{raw}:{raw}:ro" in volumes
    assert f"{data}:{data}:rw" in volumes
    assert f"{out}:{out}:rw" in volumes
    assert f"{split.parent}:{split.parent}:rw" in volumes
    assert f"{config}:/tmp/rna2flow-config.yaml:ro" in volumes
    assert args[args.index("--raw-dir") + 1] == str(raw)
    assert args[args.index("--data-dir") + 1] == str(data)
    assert args[args.index("--out-dir") + 1] == str(out)
    assert args[args.index("--split-path") + 1] == str(split)
    assert args[-2:] == ["--trials", "2"]


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize(
    ("script", "extra"),
    [
        ("transfer_flow_labels", ["--draws", "3"]),
        ("run_topology", ["--n-repeats", "3"]),
    ],
)
def test_analysis_shell_runs_all_trials_with_overridden_paths(
    monkeypatch, tmp_path, device, script, extra
):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    docker = bin_dir / "docker"
    docker.write_text(
        "#!/usr/bin/env python3\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n"
    )
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    data = tmp_path / "processed data"
    out = tmp_path / "output data"
    data.mkdir()
    out.mkdir()
    split = tmp_path / "split file.json"
    split.write_text("{}")
    config = tmp_path / "config.yaml"
    config.write_text("{}")
    shell = SCRIPTS.parent / "shells" / f"{script}.sh"
    result = subprocess.run(
        [
            str(shell),
            "--data-dir",
            data.name,
            "--out-dir",
            out.name,
            "--split-path",
            split.name,
            "--config",
            config.name,
            "--device",
            device,
            *extra,
        ],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    args = json.loads(result.stdout)
    volumes = [args[i + 1] for i, value in enumerate(args) if value == "--volume"]
    assert f"{data}:{data}:ro" in volumes
    assert f"{out}:{out}:rw" in volumes
    assert f"{split}:/tmp/rna2flow-split.json:ro" in volumes
    assert f"{config}:/tmp/rna2flow-config.yaml:ro" in volumes
    if device == "cpu":
        assert "--gpus" not in args
    else:
        assert args[args.index("--gpus") + 1] == '"device=6"'
    assert f"/app/scripts/{script}.py" in args
    assert "--all-trials" in args
    assert args[args.index("--device") + 1] == device
    assert args[args.index("--data-dir") + 1] == str(data)
    assert args[args.index("--out-dir") + 1] == str(out)
    assert args[args.index("--split-path") + 1] == "/tmp/rna2flow-split.json"
    assert args[-2:] == extra


@pytest.mark.parametrize("script", ["transfer_flow_labels", "run_topology"])
def test_analysis_shell_rejects_missing_input_paths(tmp_path, script):
    shell = SCRIPTS.parent / "shells" / f"{script}.sh"
    result = subprocess.run(
        [
            str(shell),
            "--data-dir",
            str(tmp_path / "missing"),
            "--out-dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "must exist" in result.stderr
