"""Direct cell-cloud learning and paired-sample unbalanced OT evaluation."""

import hashlib
import json
import shutil
import time
from collections import Counter
from pathlib import Path

import anndata as ad
import h5py
import joblib
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .data import PairedData, load_split
from .losses import sample_loss
from .models import PCALinearFlow, RNA2Flow
from .uot import sinkhorn_divergence


DEFAULT_CONFIG = {
    "objective": "paired_cell_cloud_unbalanced_sinkhorn_divergence",
    "seed": 0, "device": "cpu", "num_threads": 2,
    "linear_uot": {"n_components": [20], "l2": [1e-3],
                   "epochs": 200, "patience": 25, "lr": 3e-3},
    "model": {"latent_dim": 16, "noise_dim": 4, "hidden": [128, 64], "dropout": 0.1},
    "ot": {"eps": 0.05, "rho": 1.0, "iters": 50},
    "train": {"epochs": 200, "patience": 25, "min_delta": 1e-6,
              "lr": 1e-3, "weight_decay": 1e-5, "samples_per_step": 4,
              "rna_cells_per_sample": 512, "flow_cells_per_sample": 512, "per_pop_weight": 0.0},
    "evaluation": {"seed": 2718, "validation_draws": 1, "validation_cells": 256,
                   "draws": 3, "cells_per_sample": 512, "iters": 100},
}


def _json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def dataset_fingerprint(path):
    """Hash cell-cloud inputs and sample pairing; mean tables are not used."""
    digest = hashlib.sha256()
    for name in ("rna.h5ad", "flow.h5ad", "samples.csv", "split.json"):
        digest.update(name.encode())
        with (Path(path) / name).open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def prepare_benchmark(out_dir, config):
    if config.get("objective") != DEFAULT_CONFIG["objective"]:
        raise ValueError("Expected the paired cell-cloud UOT benchmark configuration.")
    if config["ot"]["rho"] is None or not np.isfinite(config["ot"]["rho"]) or config["ot"]["rho"] <= 0:
        raise ValueError("This benchmark requires finite positive unbalanced-OT rho.")
    if config["train"]["per_pop_weight"] != 0:
        raise ValueError("This benchmark does not use population-label supervision.")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "benchmark_config.yaml"
    if path.exists() and yaml.safe_load(path.read_text()) != config:
        raise ValueError("Benchmark settings differ from the saved run; replace outputs or select a new directory.")
    if not path.exists():
        path.write_text(yaml.safe_dump(config, sort_keys=False))
    return out


def load_saved_run(out_dir):
    """Read a completed/partial run for plotting without fitting or writing files.

    The recorded configuration is authoritative for visualization; current code
    defaults and the visualization machine's available devices are irrelevant.
    Only completed conditions represented in the saved tables are returned.
    """
    out = Path(out_dir)
    required = ("benchmark_config.yaml", "results.csv", "predictions.csv", "donor_metrics.csv")
    missing = [name for name in required if not (out / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Saved run at {out} is missing {', '.join(missing)}. "
            "Choose a run with saved results, or enable training to create/resume one."
        )
    config = yaml.safe_load((out / "benchmark_config.yaml").read_text())
    try:
        results = pd.read_csv(out / "results.csv")
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"No completed condition results are saved at {out} yet.") from exc
    expected = {"case_id", "model", "split", "sweep", "uot"}
    if not expected.issubset(results.columns) or results.empty:
        raise ValueError(f"Expected saved cell-cloud UOT results at {out}.")
    columns = [c for c in ("case_id", "sweep", "rna_dispersion", "weight") if c in results]
    return {
        "config": config, "results": results,
        "predictions": pd.read_csv(out / "predictions.csv"),
        "donor_metrics": pd.read_csv(out / "donor_metrics.csv"),
        "cases": results[columns].drop_duplicates("case_id").reset_index(drop=True),
    }


def _read_training_assay(path):
    # Read required arrays only, including files with newer nullable uns metadata.
    with h5py.File(path, "r") as handle:
        return ad.AnnData(X=ad.io.read_elem(handle["X"]),
                          obs=ad.io.read_elem(handle["obs"]),
                          var=ad.io.read_elem(handle["var"]))


class BenchmarkData:
    """Cell clouds with strict sample pairing and donor-disjoint splits."""

    def __init__(self, data_dir):
        self.path = Path(data_dir)
        self.paired = PairedData(self.path, reader=_read_training_assay)
        self.ids, self.genes, self.markers = self.paired.sample_ids, self.paired.genes, self.paired.markers
        self.split = load_split(self.path / "split.json")
        if set(self.split) != {"train", "val", "test"} or not all(self.split.values()):
            raise ValueError("Expected nonempty train/val/test splits.")
        all_ids = [s for ids in self.split.values() for s in ids]
        if len(set(all_ids)) != len(all_ids) or set(all_ids) != set(self.ids):
            raise ValueError("Splits must contain each paired sample exactly once.")
        donors = [set(self.paired.donor(s) for s in ids) for ids in self.split.values()]
        if any(a & b for i, a in enumerate(donors) for b in donors[i + 1:]):
            raise ValueError("Donor leakage across splits.")
        self.position = {sid: i for i, sid in enumerate(self.ids)}
        self.flow_mean, self.flow_std = [v.numpy().copy() for v in self.paired.flow_stats(self.split["train"])]
        self.standardized = False

    def weights(self, ids):
        donors = [self.paired.donor(s) for s in ids]
        counts = Counter(donors)
        return np.asarray([1 / (len(counts) * counts[d]) for d in donors])

    def prepare(self, device):
        if not self.standardized:
            self.paired.standardize_flow(torch.from_numpy(self.flow_mean), torch.from_numpy(self.flow_std))
            self.standardized = True
        for group in (self.paired._rna, self.paired._flow):
            for sample in group.values():
                sample["X"] = sample["X"].to(device)


def donor_average(scores):
    """Draws -> sample mean -> donor mean -> equal-weight donor average."""
    samples = scores.groupby(["sample_id", "donor_id"], observed=True).uot.mean().reset_index()
    donors = samples.groupby("donor_id", observed=True).uot.mean()
    return {"uot": float(donors.mean()), "n_donors": len(donors),
            "donor_std": float(donors.std(ddof=1)) if len(donors) > 1 else 0.0}


def _indices(n, limit, seed):
    return torch.randperm(n, generator=torch.Generator().manual_seed(seed))[:min(n, limit)]


def _seed(data, sid, draw, config):
    return config["evaluation"]["seed"] + data.position[sid] * 10000 + draw * 10


@torch.no_grad()
def predict_cloud(model, data, sid, indices, noise_seed):
    """One flow event per selected RNA cell, in train-standardized coordinates."""
    device = next(model.parameters()).device
    x, _ = data.paired.rna_cells(sid)
    x = x[indices.to(x.device)].to(device)
    model.eval()
    if isinstance(model, PCALinearFlow):
        return model(x)
    if not isinstance(model, RNA2Flow):
        raise TypeError("Expected a PCA-linear or RNA2Flow cell generator.")
    z = model.encode(x)
    generator = torch.Generator(device=device).manual_seed(noise_seed)
    noise = torch.randn(len(z), model.noise_dim, generator=generator, device=device)
    return model.decoder(torch.cat([z, noise], dim=1))


def _training_flow_cloud(data, n, seed, device):
    # Sample donors uniformly, then their samples and events, using training data only.
    rng = np.random.default_rng(seed)
    by_donor = {}
    for sid in data.split["train"]:
        by_donor.setdefault(data.paired.donor(sid), []).append(sid)
    donors = list(by_donor)
    rows = []
    for _ in range(n):
        sid = rng.choice(by_donor[donors[int(rng.integers(len(donors)))]] )
        events, _ = data.paired.flow_cells(sid)
        rows.append(events[int(rng.integers(len(events)))])
    return torch.stack(rows).to(device)


@torch.no_grad()
def score_model(model, data, ids, config, validation=False, keep_clouds=False):
    """Compute UOT inside each paired sample; never transport across donors."""
    ecfg = config["evaluation"]
    cells = ecfg["validation_cells"] if validation else ecfg["cells_per_sample"]
    draws = ecfg["validation_draws"] if validation else ecfg["draws"]
    device = torch.device(config["device"])
    data.prepare(device)
    rows, clouds = [], []
    for sid in ids:
        x, _ = data.paired.rna_cells(sid)
        y, _ = data.paired.flow_cells(sid)
        for draw in range(draws):
            seed = _seed(data, sid, draw, config)
            ix = _indices(len(x), cells, seed)
            iy = _indices(len(y), cells, seed + 1)
            real = y[iy.to(y.device)]
            fake = (_training_flow_cloud(data, len(ix), seed + 3, device) if model is None
                    else predict_cloud(model, data, sid, ix, seed + 2))
            loss = sinkhorn_divergence(fake, real, config["ot"]["eps"],
                                       config["ot"]["rho"], ecfg["iters"])
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite evaluation UOT for {sid}.")
            rows.append({"sample_id": sid, "donor_id": str(data.paired.donor(sid)),
                         "draw": draw, "uot": float(loss),
                         "generated_cells": len(fake), "real_cells": len(real)})
            if keep_clouds:
                clouds.append((sid, draw, fake.cpu().numpy(), real.cpu().numpy()))
    return pd.DataFrame(rows), clouds


def fit_pca(data, config):
    """PCA/scaler use training RNA cells only; no sample-mean regression targets."""
    train = np.concatenate([data.paired.rna_cells(s)[0].cpu().numpy() for s in data.split["train"]])
    dimensions = [d for d in config["linear_uot"]["n_components"] if 0 < d <= min(train.shape)]
    if not dimensions:
        raise ValueError("No supported PCA dimension in configuration.")
    with threadpool_limits(limits=config["num_threads"]):
        pca = PCA(n_components=max(dimensions), svd_solver="randomized", random_state=config["seed"])
        scores = pca.fit_transform(train)
    return pca, StandardScaler().fit(scores), dimensions


def load_model(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if ckpt["kind"] == "pca_linear_uot":
        model = PCALinearFlow(len(ckpt["genes"]), ckpt["n_components"], len(ckpt["markers"]))
    elif ckpt["kind"] == "rna2flow":
        model = RNA2Flow(len(ckpt["genes"]), len(ckpt["markers"]), **ckpt["config"]["model"])
    else:
        raise ValueError("Unknown checkpoint kind.")
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


def _file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _checkpoint_path(out, model_directory):
    folder = out / model_directory
    checkpoint = folder / "generator.pt"
    if not checkpoint.exists():
        reference = json.loads((folder / "reference.json").read_text())
        checkpoint = out.parent.parent / reference["model_directory"] / "generator.pt"
    return checkpoint


@torch.no_grad()
def ensure_population_clouds(data_dir, out_dir, config, *, split="test", device="cpu"):
    """Cache full-cell diagnostic predictions from frozen saved checkpoints.

    Uses every RNA cell once per draw, without resampling; neural residual noise
    varies between draws while the deterministic linear clouds repeat. Includes
    the full paired real flow and an equally sized training-flow reference. This
    performs no OT scoring or model fitting and leaves global UOT artifacts alone.
    Cache identity includes input contents, checkpoint contents, and draw settings.
    """
    out = Path(out_dir)
    checkpoints = {name: _checkpoint_path(out, directory) for name, directory in
                   (("pca_linear_uot", "linear_uot"), ("rna2flow", "rna2flow"))}
    source_signature = dataset_fingerprint(data_dir)
    recorded_signature = out / "run_signature.json"
    if recorded_signature.exists():
        if json.loads(recorded_signature.read_text())["source_signature"] != source_signature:
            raise ValueError(f"Simulation inputs differ from the saved trained run: {data_dir}")
    identity = {
        "source_signature": source_signature,
        "checkpoints": {name: _file_digest(path) for name, path in checkpoints.items()},
        "split": split, "draws": config["evaluation"]["draws"],
        "seed": config["evaluation"]["seed"], "device": str(device),
        "cells": "all RNA and real flow cells in each paired sample",
    }
    signature = _signature(identity)
    cloud_path, metadata_path = out / "population_cell_clouds.h5ad", out / "population_cell_clouds.json"
    if cloud_path.exists() and metadata_path.exists():
        if json.loads(metadata_path.read_text()).get("signature") == signature:
            cached = ad.read_h5ad(cloud_path)
            if cached.uns.get("population_signature") == signature:
                return cached
    data = BenchmarkData(data_dir)
    if split not in data.split or not data.split[split]:
        raise ValueError(f"No paired samples for split {split}")
    data.prepare(device)
    models = {"training_flow": None}
    for name, checkpoint_path in checkpoints.items():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint["genes"] != data.genes or checkpoint["markers"] != data.markers:
            raise ValueError("Checkpoint feature order differs from the diagnostic inputs.")
        np.testing.assert_allclose(checkpoint["flow_mean"], data.flow_mean, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(checkpoint["flow_std"], data.flow_std, rtol=1e-6, atol=1e-6)
        models[name] = load_model(checkpoint_path, device)
    arrays, observations = [], []
    for sid in data.split[split]:
        x, _ = data.paired.rna_cells(sid)
        y, _ = data.paired.flow_cells(sid)
        indices = torch.arange(len(x))
        for draw in range(config["evaluation"]["draws"]):
            seed = _seed(data, sid, draw, config)
            batches = {"real_flow": y}
            for name, model in models.items():
                batches[name] = (_training_flow_cloud(data, len(x), seed + 3, device) if model is None
                                 else predict_cloud(model, data, sid, indices, seed + 2))
            for name, values in batches.items():
                values = values.cpu().numpy() * data.flow_std + data.flow_mean
                if not np.isfinite(values).all():
                    raise RuntimeError(f"Nonfinite population diagnostic cloud: {sid}, {name}")
                arrays.append(values.astype(np.float32))
                observations.append(pd.DataFrame({
                    "model": name, "sample_id": sid, "donor_id": str(data.paired.donor(sid)),
                    "split": split, "draw": draw,
                    "input_cell_index": np.arange(len(values)) if name in checkpoints else -1,
                }, index=[f"{name}_{sid}_{draw}_{i}" for i in range(len(values))]))
    clouds = ad.AnnData(np.vstack(arrays), obs=pd.concat(observations))
    clouds.var_names = data.markers
    clouds.uns["population_signature"] = signature
    clouds.uns["coordinates"] = "transformed flow units; inverse of training-flow standardization"
    clouds.uns["cell_policy"] = identity["cells"]
    clouds.uns["draw_policy"] = "all RNA cells each draw; linear draws identical, neural noise varies"
    clouds.write_h5ad(cloud_path, compression="gzip")
    _json(metadata_path, {"signature": signature, **identity})
    return clouds


def _train(model, kind, data, config, out_dir, l2=0.0, n_components=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "training_summary.json").exists():
        return load_model(out / "generator.pt", config["device"])
    started = time.perf_counter()
    torch.set_num_threads(config["num_threads"])
    torch.manual_seed(config["seed"])
    rng = np.random.default_rng(config["seed"])
    data.prepare(config["device"])
    model = model.to(config["device"])
    tcfg = config["train"]
    policy = config["linear_uot"] if kind == "pca_linear_uot" else tcfg
    optimizer = torch.optim.AdamW(model.parameters(), lr=policy["lr"],
                                  weight_decay=0 if kind == "pca_linear_uot" else tcfg["weight_decay"])
    train_ids = data.split["train"]
    weights = dict(zip(train_ids, data.weights(train_ids)))
    best, best_epoch, stale, history = float("inf"), -1, 0, []
    for epoch in range(policy["epochs"]):
        model.train()
        order = rng.permutation(train_ids)
        losses, penalties = [], []
        for start in range(0, len(order), tcfg["samples_per_step"]):
            batch = order[start:start + tcfg["samples_per_step"]]
            transport = torch.stack([
                sample_loss(model, data.paired, sid, config,
                            torch.Generator().manual_seed(config["seed"] + epoch * len(data.ids) + data.position[sid]))
                * len(train_ids) * weights[sid] for sid in batch
            ]).mean()
            penalty = l2 * model.linear.weight.square().sum() if kind == "pca_linear_uot" else transport.new_zeros(())
            objective = transport + penalty
            if not torch.isfinite(objective):
                raise RuntimeError(f"Nonfinite training loss for {kind}.")
            optimizer.zero_grad()
            objective.backward()
            optimizer.step()
            losses.append(float(transport.detach()))
            penalties.append(float(penalty.detach()))
        val_rows, _ = score_model(model, data, data.split["val"], config, validation=True)
        val = donor_average(val_rows)["uot"]
        history.append({"epoch": epoch + 1, "train_uot": float(np.mean(losses)),
                        "train_l2_penalty": float(np.mean(penalties)),
                        "train_objective": float(np.mean(losses) + np.mean(penalties)), "val_uot": val})
        pd.DataFrame(history).to_csv(out / "training_history.csv", index=False)
        if val < best - tcfg["min_delta"]:
            best, best_epoch, stale = val, epoch + 1, 0
            torch.save({"kind": kind, "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "config": config, "genes": data.genes, "markers": data.markers,
                        "n_components": n_components, "l2": l2, "best_epoch": best_epoch, "val_uot": best,
                        "flow_mean": data.flow_mean, "flow_std": data.flow_std,
                        "training_sample_ids": train_ids, "validation_sample_ids": data.split["val"]},
                       out / "generator.pt")
        else:
            stale += 1
        if epoch == 0 or (epoch + 1) % 10 == 0 or stale >= policy["patience"]:
            print(f"    {kind} epoch {epoch + 1:2d}: train UOT={np.mean(losses):.5f}, val UOT={val:.5f}", flush=True)
        if stale >= policy["patience"]:
            break
    _json(out / "training_summary.json", {
        "fit_seconds": time.perf_counter() - started, "best_epoch": best_epoch,
        "epochs_run": len(history), "val_uot": best, "n_components": n_components,
        "l2": l2, "checkpoint_selection": "paired-sample UOT, averaged equally across validation donors",
    })
    torch.save({"mean": torch.from_numpy(data.flow_mean), "std": torch.from_numpy(data.flow_std)},
               out / "flow_stats.pt")
    return load_model(out / "generator.pt", config["device"])


def fit_linear_uot(data, config, out_dir):
    """Fit the affine generator directly to clouds, tuning PCs/L2 by validation UOT."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "training_summary.json").exists():
        return load_model(out / "generator.pt", config["device"])
    started = time.perf_counter()
    pca, scaler, dimensions = fit_pca(data, config)
    joblib.dump({"pca": pca, "pc_scaler": scaler, "genes": data.genes,
                 "training_sample_ids": data.split["train"]}, out / "pca.joblib")
    tuning = []
    for dimension in dimensions:
        for l2 in config["linear_uot"]["l2"]:
            folder = out / "candidates" / f"pc_{dimension}_l2_{l2:g}"
            torch.manual_seed(config["seed"])
            model = PCALinearFlow(len(data.genes), dimension, len(data.markers))
            model.set_projection(pca, scaler)
            print(f"  Linear candidate: {dimension} PCs, L2={l2:g}", flush=True)
            _train(model, "pca_linear_uot", data, config, folder, l2, dimension)
            record = json.loads((folder / "training_summary.json").read_text())
            tuning.append({**record, "candidate_path": str(folder.relative_to(out))})
    table = pd.DataFrame(tuning).sort_values(["val_uot", "n_components", "l2"]).reset_index(drop=True)
    table.to_csv(out / "tuning_results.csv", index=False)
    best = table.iloc[0]
    selected = out / best.candidate_path
    for name in ("generator.pt", "training_history.csv", "flow_stats.pt"):
        shutil.copy2(selected / name, out / name)
    summary = json.loads((selected / "training_summary.json").read_text())
    summary.update(fit_seconds=time.perf_counter() - started, candidates=len(table),
                   selected_candidate=best.candidate_path)
    _json(out / "training_summary.json", summary)
    print(f"Selected linear: {int(best.n_components)} PCs, L2={best.l2:g}, validation UOT={best.val_uot:.5f}", flush=True)
    return load_model(out / "generator.pt", config["device"])


def train_generator(data, config, out_dir):
    torch.manual_seed(config["seed"])
    model = RNA2Flow(len(data.genes), len(data.markers), **config["model"])
    return _train(model, "rna2flow", data, config, out_dir)


def evaluate_case(data, linear, generator, config, out_dir, case_id, source_signature):
    """Evaluate paired validation/test clouds and preserve actual predicted events."""
    out = Path(out_dir)
    models = {"training_flow": None, "pca_linear_uot": linear, "rna2flow": generator}
    summaries = {
        "training_flow": {"fit_seconds": 0.0},
        "pca_linear_uot": json.loads((out / "linear_uot/training_summary.json").read_text()),
        "rna2flow": json.loads((out / "rna2flow/training_summary.json").read_text()),
    }
    metrics, frames, event_arrays, event_obs = {}, [], [], []
    for name, model in models.items():
        metrics[name] = {}
        for split in ("val", "test"):
            scores, clouds = score_model(model, data, data.split[split], config, keep_clouds=True)
            metrics[name][split] = donor_average(scores)
            scores.insert(0, "case_id", case_id)
            scores.insert(1, "model", name)
            scores["split"] = split
            frames.append(scores)
            for sid, draw, fake, real in clouds:
                batches = [(name, fake)]
                # Save each real target once, rather than once per model.
                if name == "training_flow":
                    batches.append(("real_flow", real))
                for cloud_name, values in batches:
                    event_arrays.append(values * data.flow_std + data.flow_mean)
                    event_obs.append(pd.DataFrame({
                        "model": cloud_name, "sample_id": sid, "donor_id": str(data.paired.donor(sid)),
                        "split": split, "draw": draw,
                    }, index=[f"{cloud_name}_{sid}_{draw}_{i}" for i in range(len(values))]))
    predictions = pd.concat(frames, ignore_index=True)
    predictions.to_csv(out / "predictions.csv", index=False)
    donor_rows = predictions.groupby(["case_id", "model", "split", "sample_id", "donor_id"],
                                     observed=True).uot.mean().reset_index()
    donor_rows = donor_rows.groupby(["case_id", "model", "split", "donor_id"], observed=True).uot.mean().reset_index()
    donor_rows.to_csv(out / "donor_metrics.csv", index=False)
    events = ad.AnnData(np.vstack(event_arrays).astype(np.float32), obs=pd.concat(event_obs))
    events.var_names = data.markers
    events.uns["coordinates"] = "transformed flow units; inverse of training-flow standardization"
    events.uns["metric"] = "UOT is computed separately inside paired samples, before donor averaging"
    events.write_h5ad(out / "cell_clouds.h5ad", compression="gzip")
    payload = {
        "case_id": case_id, "source_signature": source_signature,
        "config_signature": _signature(config), "reused_from": None,
        "metric": "debiased unbalanced Sinkhorn divergence between paired cell clouds",
        "metrics": metrics, "training": summaries,
    }
    _json(out / "metrics.json", payload)
    return payload


def prepare_condition(data_dir, out_dir, config, source_signature=None):
    out = Path(out_dir)
    source_signature = source_signature or dataset_fingerprint(data_dir)
    signature = {"source_signature": source_signature, "config_signature": _signature(config)}
    out.mkdir(parents=True, exist_ok=True)
    path = out / "run_signature.json"
    if path.exists() and json.loads(path.read_text()) != signature:
        raise ValueError(f"Data/configuration changed for {out}; replace outputs or use a new directory.")
    _json(path, signature)
    return source_signature


def run_condition(data_dir, out_dir, config, case_id, source_signature=None):
    out = Path(out_dir)
    source_signature = prepare_condition(data_dir, out, config, source_signature)
    if (out / "metrics.json").exists():
        for name in ("predictions.csv", "donor_metrics.csv", "cell_clouds.h5ad"):
            if not (out / name).exists():
                raise FileNotFoundError(f"Completed condition is missing {name}: {out}")
        print(f"Reusing completed condition: {case_id}", flush=True)
        return json.loads((out / "metrics.json").read_text())
    print(f"Training paired-cloud condition: {case_id}", flush=True)
    data = BenchmarkData(data_dir)
    with threadpool_limits(limits=config["num_threads"]):
        linear = fit_linear_uot(data, config, out / "linear_uot")
        generator = train_generator(data, config, out / "rna2flow")
        return evaluate_case(data, linear, generator, config, out, case_id, source_signature)


def aggregate_results(data_root, out_dir):
    index = pd.read_csv(Path(data_root) / "sweep_index.csv")
    results, predictions, donors = [], [], []
    for _, case in index.iterrows():
        folder = Path(out_dir) / case.case_id
        if not (folder / "metrics.json").exists():
            continue
        payload = json.loads((folder / "metrics.json").read_text())
        predictions.append(pd.read_csv(folder / "predictions.csv"))
        donors.append(pd.read_csv(folder / "donor_metrics.csv"))
        for model, splits in payload["metrics"].items():
            for split, scores in splits.items():
                results.append({"case_id": case.case_id, "sweep": case.sweep,
                                "rna_dispersion": float(case.get("rna_dispersion", 0)),
                                "weight": case.weight, "model": model, "split": split,
                                "reused_from": payload["reused_from"],
                                **payload["training"][model], **scores})
    table = pd.DataFrame(results)
    table.to_csv(Path(out_dir) / "results.csv", index=False)
    if predictions:
        pd.concat(predictions, ignore_index=True).to_csv(Path(out_dir) / "predictions.csv", index=False)
        pd.concat(donors, ignore_index=True).to_csv(Path(out_dir) / "donor_metrics.csv", index=False)
    return table


def run_benchmark(data_root, out_dir, config, case_ids=None):
    out = prepare_benchmark(out_dir, config)
    index = pd.read_csv(Path(data_root) / "sweep_index.csv")
    if case_ids is not None:
        unknown = set(case_ids) - set(index.case_id)
        if unknown:
            raise ValueError(f"Unknown conditions: {sorted(unknown)}")
        index = index[index.case_id.isin(case_ids)]
    canonical = {}
    for _, case in index.iterrows():
        source, target = Path(data_root) / case.relative_path, out / case.case_id
        fingerprint = dataset_fingerprint(source)
        if fingerprint in canonical and not (target / "metrics.json").exists():
            original_id = canonical[fingerprint]
            original = out / original_id
            payload = json.loads((original / "metrics.json").read_text())
            payload.update(case_id=case.case_id, reused_from=original_id)
            target.mkdir(parents=True, exist_ok=True)
            for model in ("linear_uot", "rna2flow"):
                (target / model).mkdir(exist_ok=True)
                _json(target / model / "reference.json", {"canonical_case": original_id,
                       "model_directory": str((original / model).relative_to(out))})
            for name in ("predictions.csv", "donor_metrics.csv"):
                frame = pd.read_csv(original / name)
                frame["case_id"] = case.case_id
                frame.to_csv(target / name, index=False)
            shutil.copy2(original / "cell_clouds.h5ad", target / "cell_clouds.h5ad")
            _json(target / "run_signature.json", {"source_signature": fingerprint,
                                                   "config_signature": _signature(config)})
            _json(target / "metrics.json", payload)
            print(f"Shared normal control: {case.case_id} -> {original_id}", flush=True)
        else:
            run_condition(source, target, config, case.case_id, fingerprint)
        canonical.setdefault(fingerprint, case.case_id)
        aggregate_results(data_root, out)
    return aggregate_results(data_root, out)
