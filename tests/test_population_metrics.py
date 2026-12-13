import anndata as ad
import numpy as np
import pandas as pd
import pytest

from rna2flow.population_metrics import aggregate_plasmablast_donors, plasmablast_cloud_metrics


class Gate:
    def predict(self, x):
        return np.where(x[:, 0] > 0, "plasmablast", "other")


def fixtures():
    real = ad.AnnData(np.array([[1., 0.], [2., 1.], [-1., 0.], [-2., 1.]], dtype=np.float32),
                      obs=pd.DataFrame({"sample_id": ["s"] * 4, "donor_id": ["d"] * 4,
                                        "population": ["plasmablast"] * 2 + ["other"] * 2},
                                       index=[f"r{i}" for i in range(4)]))
    fake = ad.AnnData(real.X.copy(), obs=pd.DataFrame({"sample_id": ["s"] * 4,
        "donor_id": ["d"] * 4, "split": ["test"] * 4, "model": ["rna2flow"] * 4,
        "draw": [0] * 4}, index=[f"f{i}" for i in range(4)]))
    return real, fake


def score(real, fake):
    return plasmablast_cloud_metrics(fake, real, Gate(), np.zeros(2), np.ones(2),
                                     {"eps": .05, "rho": 1., "iters": 100})


def test_fraction_and_conditional_shape_are_distinct():
    real, fake = fixtures()
    # Four generated plasmablasts, duplicating the two real plasmablast profiles.
    fake.X = np.tile(real.X[:2], (2, 1))
    row = score(real, fake).iloc[0]
    assert row.predicted_fraction == 1 and row.real_fraction == .5
    assert row.fraction_error == .5
    assert abs(row.plasmablast_uot) < 1e-6
    assert row.n_real_cells == 4 and row.n_real_plasmablasts == 2
    fake.X[:, 1] += 4
    assert score(real, fake).iloc[0].plasmablast_uot > .1


@pytest.mark.parametrize("missing", ["real", "predicted"])
def test_missing_population_has_no_fabricated_distance(missing):
    real, fake = fixtures()
    if missing == "real":
        real.obs["population"] = "other"
    else:
        fake.X[:, 0] = -1
    row = score(real, fake).iloc[0]
    assert np.isnan(row.plasmablast_uot)
    assert row.distance_status == f"no_{missing}_plasmablasts"


def test_pairing_is_checked():
    real, fake = fixtures()
    fake.obs["donor_id"] = "wrong"
    with pytest.raises(ValueError, match="donor mismatch"):
        score(real, fake)


def test_donor_averaging_weights_samples_equally_and_exposes_missing_draws():
    real, fake = fixtures()
    row = score(real, fake).assign(case_id="normal")
    a = pd.concat([row.assign(draw=0, predicted_fraction=0.),
                   row.assign(draw=1, predicted_fraction=.2)], ignore_index=True)
    b = row.assign(sample_id="second", predicted_fraction=1.)
    donor = aggregate_plasmablast_donors(pd.concat([a, b])).iloc[0]
    assert donor.predicted_fraction == pytest.approx(.55)
    assert donor.n_samples == 2 and donor.n_draws == 3
    a.loc[a.draw == 0, "plasmablast_uot"] = 2.
    a.loc[a.draw == 1, ["plasmablast_uot", "distance_status"]] = [np.nan, "no_predicted_plasmablasts"]
    b["plasmablast_uot"] = 6.
    donor = aggregate_plasmablast_donors(pd.concat([a, b])).iloc[0]
    assert donor.plasmablast_uot == pytest.approx(4.) and donor.n_valid_draws == 2
    assert donor.predicted_fraction == pytest.approx(.55)  # abundance retains the empty draw
    assert donor.draw_coverage == pytest.approx(2 / 3)
    assert donor.distance_status == "partial_population_coverage"
    assert donor.n_valid_samples == 2
    b["plasmablast_uot"], b["distance_status"] = np.nan, "no_predicted_plasmablasts"
    donor = aggregate_plasmablast_donors(pd.concat([a, b])).iloc[0]
    assert donor.plasmablast_uot == 2. and donor.n_valid_samples == 1
    a["plasmablast_uot"], a["distance_status"] = np.nan, "no_predicted_plasmablasts"
    donor = aggregate_plasmablast_donors(pd.concat([a, b])).iloc[0]
    assert np.isnan(donor.plasmablast_uot) and donor.n_valid_draws == 0
    assert donor.distance_status == "no_population_overlap"


def test_conditional_shape_weights_valid_samples_equally():
    real, fake = fixtures()
    row = score(real, fake).assign(case_id="normal")
    draws = pd.concat([row.assign(draw=0, plasmablast_uot=2.),
                       row.assign(draw=1, plasmablast_uot=4.),
                       row.assign(sample_id="second", draw=0, plasmablast_uot=9.)])
    donor = aggregate_plasmablast_donors(draws).iloc[0]
    assert donor.plasmablast_uot == 6.  # mean(mean(2, 4), 9), not mean(2, 4, 9)
