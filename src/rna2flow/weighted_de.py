"""Donor-level comparisons of RNA expression weighted by flow transport mass."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats


def weighted_sample_means(rna, weights, min_mass_per_cell=0.0, batch_size=256):
    """Compute flow-class weighted mean log expression for each RNA sample."""
    required = {"cell_id", "sample_id", "donor_id", "flow_class", "class_mass"}
    if not required <= set(weights.columns):
        raise ValueError(
            f"Missing weight columns: {sorted(required - set(weights.columns))}"
        )
    if min_mass_per_cell < 0 or not np.isfinite(min_mass_per_cell) or batch_size < 1:
        raise ValueError(
            "Mass threshold must be finite and nonnegative; batch size must be positive"
        )
    if not rna.obs_names.is_unique or not rna.var_names.is_unique:
        raise ValueError("RNA cell and gene names must be unique")
    if not {"sample_id", "donor_id"} <= set(rna.obs.columns):
        raise ValueError("RNA observations must contain sample_id and donor_id")
    if (
        weights[list(required)].isna().any().any()
        or rna.obs[["sample_id", "donor_id"]].isna().any().any()
    ):
        raise ValueError(
            "Cell IDs, sample IDs, donor IDs, labels and masses cannot be missing"
        )
    if weights.duplicated(["cell_id", "flow_class"]).any():
        raise ValueError("Duplicate cell/class weight rows")
    weights = weights.copy()
    weights["class_mass"] = pd.to_numeric(weights["class_mass"], errors="raise")
    if (
        not np.isfinite(weights["class_mass"]).all()
        or (weights["class_mass"] < 0).any()
    ):
        raise ValueError("Class masses must be finite and nonnegative")
    if set(weights["cell_id"]) != set(rna.obs_names):
        raise ValueError("Weight cell IDs do not match the trial RNA cells")
    labels = sorted(weights["flow_class"].unique())
    if len(labels) < 2:
        raise ValueError("At least two flow classes are required")
    obs = rna.obs[["sample_id", "donor_id"]].copy()
    if (obs.groupby("sample_id", observed=True)["donor_id"].nunique() != 1).any():
        raise ValueError("Each RNA sample must belong to exactly one donor")
    metadata = weights[["cell_id", "sample_id", "donor_id"]].drop_duplicates()
    if metadata["cell_id"].duplicated().any():
        raise ValueError("Weight rows disagree about cell sample or donor")
    metadata = metadata.set_index("cell_id").loc[rna.obs_names]
    if not np.array_equal(metadata.to_numpy(), obs.to_numpy()):
        raise ValueError("Weight sample or donor IDs do not match RNA metadata")
    matrix = weights.pivot(index="cell_id", columns="flow_class", values="class_mass")
    matrix = matrix.reindex(index=rna.obs_names, columns=labels)
    if matrix.isna().any().any():
        raise ValueError("Every RNA cell must have a weight for every flow class")
    mass = matrix.to_numpy(dtype=np.float64)

    sample_names, donor_names, means, diagnostics = [], [], [], []
    for sid, indices in obs.groupby(
        "sample_id", observed=True, sort=True
    ).indices.items():
        indices = np.sort(indices)
        donor = obs.iloc[indices[0]]["donor_id"]
        sample_mass = mass[indices]
        totals = sample_mass.sum(axis=0)
        squared = np.square(sample_mass).sum(axis=0)
        ess = np.divide(
            totals**2, squared, out=np.zeros_like(totals), where=squared > 0
        )
        per_cell = totals / len(indices)
        usable = (totals > 0) & (per_cell > min_mass_per_cell)
        sums = np.zeros((len(labels), rna.n_vars), dtype=np.float64)
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start : start + batch_size]
            x = rna.X[batch_indices]
            if hasattr(x, "toarray"):
                x = x.toarray()
            x = np.asarray(x, dtype=np.float64)
            if not np.isfinite(x).all():
                raise ValueError(f"Non-finite RNA expression in sample {sid}")
            sums += sample_mass[start : start + len(batch_indices)].T @ x
        sample_means = np.full_like(sums, np.nan)
        sample_means[usable] = sums[usable] / totals[usable, None]
        sample_names.append(sid)
        donor_names.append(donor)
        means.append(sample_means)
        diagnostics.extend(
            {
                "sample_id": sid,
                "donor_id": donor,
                "flow_class": label,
                "rna_cells": len(indices),
                "class_mass": totals[i],
                "mass_per_cell": per_cell[i],
                "effective_cells": ess[i],
                "included": bool(usable[i]),
            }
            for i, label in enumerate(labels)
        )
    return (
        labels,
        np.asarray(means),
        np.asarray(sample_names),
        np.asarray(donor_names),
        pd.DataFrame(diagnostics),
    )


def pairwise_donor_de(labels, sample_means, sample_ids, donor_ids, genes):
    """Test class differences averaged over paired samples within each donor."""
    genes = pd.Index(genes)
    if sample_means.shape != (len(sample_ids), len(labels), len(genes)) or len(
        sample_ids
    ) != len(donor_ids):
        raise ValueError(
            "Sample mean dimensions do not match samples, classes, and genes"
        )
    results, summary = [], []
    for i, j in combinations(range(len(labels)), 2):
        available = np.isfinite(sample_means[:, i, :]).all(axis=1) & np.isfinite(
            sample_means[:, j, :]
        ).all(axis=1)
        indices = np.flatnonzero(available)
        difference = sample_means[indices, i, :] - sample_means[indices, j, :]
        donors = pd.unique(donor_ids[indices])
        donor_difference = np.asarray(
            [difference[donor_ids[indices] == donor].mean(axis=0) for donor in donors]
        ).reshape(len(donors), len(genes))
        n = len(donors)
        effects = donor_difference.mean(axis=0) if n else np.full(len(genes), np.nan)
        pvalues = np.full(len(genes), np.nan)
        if n >= 2:
            variability = donor_difference.std(axis=0, ddof=1)
            testable = np.isfinite(variability) & (variability > 0)
            if testable.any():
                pvalues[testable] = stats.ttest_1samp(
                    donor_difference[:, testable], 0, axis=0
                ).pvalue
        results.append(
            pd.DataFrame(
                {
                    "class_a": labels[i],
                    "class_b": labels[j],
                    "gene": genes,
                    "mean_log_expression_difference": effects,
                    "n_donors": n,
                    "n_paired_samples": len(indices),
                    "p_value": pvalues,
                }
            )
        )
        summary.append(
            {
                "class_a": labels[i],
                "class_b": labels[j],
                "n_donors": n,
                "n_paired_samples": len(indices),
                "n_tested_genes": np.isfinite(pvalues).sum(),
            }
        )
    result = pd.concat(results, ignore_index=True)
    result["fdr_bh"] = np.nan
    valid = result["p_value"].notna()
    if valid.any():
        p = result.loc[valid, "p_value"].to_numpy()
        order = np.argsort(p)
        adjusted = np.minimum.accumulate(
            (p[order] * len(p) / np.arange(1, len(p) + 1))[::-1]
        )[::-1]
        q = np.empty_like(p)
        q[order] = np.minimum(adjusted, 1)
        result.loc[valid, "fdr_bh"] = q
    return result, pd.DataFrame(summary)
