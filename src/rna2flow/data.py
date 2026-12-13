import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import torch


def load_config(path):
    import yaml

    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def age_to_class(age, bins):
    # bins are interior edges, e.g. [45, 65] -> 3 classes
    return int(np.digitize(age, bins))


def _dense(X):
    return X.toarray() if hasattr(X, "toarray") else np.asarray(X)


class PairedData:
    """RNA and flow cells grouped by sample. Cells are not matched across modalities."""

    def __init__(self, data_dir, pop_key="population", device="cpu", reader=None):
        data_dir = Path(data_dir)
        reader = ad.read_h5ad if reader is None else reader
        self.rna = reader(data_dir / "rna.h5ad")
        self.flow = reader(data_dir / "flow.h5ad")
        self.samples = pd.read_csv(data_dir / "samples.csv").set_index("sample_id")
        self.pop_key = pop_key
        self.device = device

        shared = sorted(
            set(self.rna.obs["sample_id"])
            & set(self.flow.obs["sample_id"])
            & set(self.samples.index)
        )
        self.sample_ids = shared
        self.genes = list(self.rna.var_names)
        self.markers = list(self.flow.var_names)

        self._rna = self._group(self.rna)
        self._flow = self._group(self.flow)

    def _group(self, adata):
        out = {}
        X = _dense(adata.X).astype(np.float32, copy=False)
        pops = (
            adata.obs[self.pop_key].astype(str).to_numpy()
            if self.pop_key in adata.obs
            else None
        )
        for sid, idx in adata.obs.groupby("sample_id", observed=True).indices.items():
            if sid not in self.sample_ids:
                continue
            out[sid] = {
                "X": torch.from_numpy(X[idx]).to(self.device),
                "pop": pops[idx] if pops is not None else None,
            }
        return out

    @property
    def has_pops(self):
        if not self._rna or not self._flow:
            return False
        return (
            next(iter(self._rna.values()))["pop"] is not None
            and next(iter(self._flow.values()))["pop"] is not None
        )

    def flow_stats(self, sids):
        X = torch.cat([self._flow[s]["X"] for s in sids if s in self._flow])
        return X.mean(0), X.std(0).clamp_min(1e-6)

    def standardize_flow(self, mean, std):
        for d in self._flow.values():
            d["X"] = (d["X"] - mean) / std

    def rna_cells(self, sid, n=None, gen=None):
        return self._take(self._rna[sid], n, gen)

    def flow_cells(self, sid, n=None, gen=None):
        return self._take(self._flow[sid], n, gen)

    def _take(self, d, n, gen):
        if n is None or n >= len(d["X"]):
            return d["X"], d["pop"]
        idx = torch.randperm(len(d["X"]), generator=gen)[:n]
        pop = d["pop"][idx.numpy()] if d["pop"] is not None else None
        return d["X"][idx.to(d["X"].device)], pop

    def donor(self, sid):
        return self.samples.loc[sid, "donor_id"]

    def age(self, sid):
        return float(self.samples.loc[sid, "age"])


def make_donor_split(
    samples_csv, out_path, val_frac=0.15, test_frac=0.15, seed=0, age_bins=None
):
    """Split donors randomly, optionally stratifying by sample age class."""
    # split by donor so no donor's timepoints leak across splits
    df = pd.read_csv(samples_csv)
    rng = np.random.default_rng(seed)
    if age_bins is None:
        donors = df.donor_id.unique()
        rng.shuffle(donors)
        n_test = int(len(donors) * test_frac)
        n_val = int(len(donors) * val_frac)
        test_donors = set(donors[:n_test])
        val_donors = set(donors[n_test : n_test + n_val])
        train_donors = set(donors[n_test + n_val :])
    else:
        bins = np.asarray(age_bins, dtype=float)
        if (
            bins.ndim != 1
            or not len(bins)
            or not np.isfinite(bins).all()
            or (np.diff(bins) <= 0).any()
        ):
            raise ValueError("Age bins must be finite, strictly increasing edges.")
        if not (0 < val_frac < 1 and 0 < test_frac < 1 and val_frac + test_frac < 1):
            raise ValueError(
                "Validation and test fractions must be positive and sum to less than 1."
            )
        if df[["sample_id", "donor_id", "age"]].isna().any().any():
            raise ValueError("Sample IDs, donor IDs, and ages must not be missing.")
        if df.sample_id.duplicated().any():
            raise ValueError("Sample IDs must be unique.")
        ages = pd.to_numeric(df.age, errors="raise").to_numpy()
        if not np.isfinite(ages).all():
            raise ValueError("Ages must be finite.")
        donor_classes = (
            df.assign(age_class=np.digitize(ages, bins))
            .groupby("donor_id", sort=True)
            .age_class
        )
        if (donor_classes.nunique() != 1).any():
            raise ValueError("A donor has samples in more than one age class.")
        donor_classes = donor_classes.first()
        test_donors, val_donors, train_donors = set(), set(), set()
        for age_class in range(len(bins) + 1):
            donors = donor_classes.index[donor_classes == age_class].to_numpy()
            if len(donors) < 3:
                raise ValueError(
                    f"Age class {age_class} requires at least 3 donors to split "
                    "across training, validation, and test."
                )
            n_test = max(1, int(len(donors) * test_frac))
            n_val = max(1, int(len(donors) * val_frac))
            if n_test + n_val >= len(donors):
                raise ValueError(
                    f"Age class {age_class} has no training donors with these fractions."
                )
            rng.shuffle(donors)
            test_donors.update(donors[:n_test])
            val_donors.update(donors[n_test : n_test + n_val])
            train_donors.update(donors[n_test + n_val :])
    out = {
        "test": df[df["donor_id"].isin(test_donors)]["sample_id"].tolist(),
        "val": df[df["donor_id"].isin(val_donors)]["sample_id"].tolist(),
        "train": df[df["donor_id"].isin(train_donors)]["sample_id"].tolist(),
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def load_split(path, trial=None):
    with open(path, encoding="utf-8") as f:
        splits = json.load(f)
    if {"train", "val", "test"} <= splits.keys():
        if trial is not None:
            raise ValueError("A trial was specified for a single-split file")
        return splits
    if trial is None:
        raise ValueError("A trial must be specified for a multi-split file")
    key = str(trial)
    if key not in splits:
        raise ValueError(f"Trial {key} not found in {path}")
    return splits[key]
