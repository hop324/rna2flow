"""Population-specific diagnostics for saved, sample-paired flow clouds."""

import numpy as np
import pandas as pd
import torch

from .uot import sinkhorn_divergence


@torch.no_grad()
def plasmablast_cloud_metrics(clouds, real_flow, classifier, flow_mean, flow_std,
                             ot_config, *, split="test"):
    """Compare each saved generated draw with its own full real flow sample.

    Real populations are simulator truth; generated populations are assignments
    from a frozen real-training-flow classifier. Conditional UOT uses unit mass
    on each plasmablast cloud and the benchmark's global training-flow scaling.
    Missing populations produce NaN distance plus an explicit status, never zero.
    """
    if list(clouds.var_names) != list(real_flow.var_names):
        raise ValueError("Generated and real flow markers must match in order.")
    mean, std = np.asarray(flow_mean), np.asarray(flow_std)
    if not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError("Flow scales must be finite and positive.")
    mask = (clouds.obs["split"] == split) & (clouds.obs["model"] != "real_flow")
    obs = clouds.obs.loc[mask].copy()
    values = np.asarray(clouds.X[mask], dtype=np.float32)
    if not len(obs):
        raise ValueError(f"No generated clouds for split {split}.")
    obs["is_plasmablast"] = classifier.predict(values) == "plasmablast"
    obs["position"] = np.arange(len(obs))
    rows, targets = [], {}
    for sid in obs.sample_id.unique():
        real_mask = real_flow.obs.sample_id == sid
        target_obs = real_flow.obs.loc[real_mask]
        if target_obs.empty or target_obs.donor_id.nunique() != 1:
            raise ValueError(f"Missing or ambiguous real flow sample: {sid}")
        target = np.asarray(real_flow.X[real_mask], dtype=np.float32)
        target = target[target_obs.population.to_numpy() == "plasmablast"]
        target = torch.as_tensor((target - mean) / std, dtype=torch.float32)
        targets[sid] = (target, len(target_obs), str(target_obs.donor_id.iloc[0]))
    keys = ["sample_id", "donor_id", "model", "draw"]
    for (sid, donor, model, draw), group in obs.groupby(keys, observed=True, sort=True):
        target, n_real, real_donor = targets[sid]
        if str(donor) != real_donor:
            raise ValueError(f"Generated/real donor mismatch for sample {sid}")
        selected = group.loc[group.is_plasmablast, "position"].to_numpy()
        n_fake_pb, n_real_pb = len(selected), len(target)
        if not n_real_pb:
            status, distance = "no_real_plasmablasts", np.nan
        elif not n_fake_pb:
            status, distance = "no_predicted_plasmablasts", np.nan
        else:
            fake = torch.as_tensor((values[selected] - mean) / std, dtype=torch.float32)
            distance = float(sinkhorn_divergence(fake, target, **ot_config))
            status = "ok"
        predicted_fraction, real_fraction = n_fake_pb / len(group), n_real_pb / n_real
        rows.append({"split": split, "sample_id": sid, "donor_id": str(donor),
                     "model": model, "draw": int(draw),
                     "n_predicted_cells": len(group), "n_real_cells": n_real,
                     "n_predicted_plasmablasts": n_fake_pb, "n_real_plasmablasts": n_real_pb,
                     "predicted_fraction": predicted_fraction, "real_fraction": real_fraction,
                     "fraction_error": predicted_fraction - real_fraction,
                     "plasmablast_uot": distance, "distance_status": status})
    return pd.DataFrame(rows)


def aggregate_plasmablast_donors(draw_metrics):
    """Average draws within samples, then samples equally within donors.

    Shape distance is conditional on nonempty paired populations: average valid
    draws within each sample, then valid samples equally within each donor.
    Abundance metrics retain all draws/samples, including zeros. Coverage exposes
    the conditioning; shape is undefined only when no sample has a valid draw.
    """
    sample_keys = ["case_id", "split", "model", "donor_id", "sample_id"]
    measures = ["predicted_fraction", "real_fraction", "fraction_error", "plasmablast_uot"]
    samples = draw_metrics.groupby(sample_keys, observed=True)[measures].mean()
    coverage = draw_metrics.assign(valid=draw_metrics.distance_status == "ok").groupby(
        sample_keys, observed=True).agg(n_draws=("valid", "size"), n_valid_draws=("valid", "sum"))
    samples = samples.join(coverage).reset_index()
    samples["has_shape"] = samples.n_valid_draws > 0
    donor_keys = ["case_id", "split", "model", "donor_id"]
    donors = samples.groupby(donor_keys, observed=True)[measures].mean()
    counts = samples.groupby(donor_keys, observed=True).agg(
        n_samples=("sample_id", "size"), n_draws=("n_draws", "sum"),
        n_valid_draws=("n_valid_draws", "sum"), n_valid_samples=("has_shape", "sum"))
    donors = donors.join(counts).reset_index()
    donors["draw_coverage"] = donors.n_valid_draws / donors.n_draws
    donors["sample_coverage"] = donors.n_valid_samples / donors.n_samples
    donors["distance_status"] = np.select(
        [donors.n_valid_draws == 0, donors.n_valid_draws < donors.n_draws],
        ["no_population_overlap", "partial_population_coverage"], default="ok")
    return donors
