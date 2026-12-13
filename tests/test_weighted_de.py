import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.sparse import csr_matrix

from rna2flow.weighted_de import pairwise_donor_de, weighted_sample_means


@pytest.fixture
def weighted_data():
    # Donor d1 has two samples; d2 has one. Each sample has an A and a B cell.
    obs = pd.DataFrame(
        {
            "sample_id": ["s1", "s1", "s2", "s2", "s3", "s3"],
            "donor_id": ["d1", "d1", "d1", "d1", "d2", "d2"],
        },
        index=[f"c{i}" for i in range(6)],
    )
    x = np.array([[3, 0], [1, 0], [5, 0], [1, 0], [8, 0], [2, 0]], dtype=float)
    rna = ad.AnnData(csr_matrix(x), obs=obs)
    rna.var_names = ["variable", "constant"]
    weights = pd.DataFrame(
        [
            {
                "cell_id": cell,
                "sample_id": row.sample_id,
                "donor_id": row.donor_id,
                "flow_class": label,
                "class_mass": float((i % 2 == 0) == (label == "A")),
            }
            for i, (cell, row) in enumerate(obs.iterrows())
            for label in ["A", "B"]
        ]
    )
    return rna, weights


def test_donor_paired_expression_and_fdr(weighted_data):
    rna, weights = weighted_data
    labels, means, samples, donors, diagnostic = weighted_sample_means(
        rna, weights, batch_size=1
    )
    result, summary = pairwise_donor_de(labels, means, samples, donors, rna.var_names)
    result = result.set_index("gene")
    # Sample differences are 2, 4 and 6; donor differences are 3 and 6.
    assert result.loc["variable", "mean_log_expression_difference"] == 4.5
    assert result.loc["variable", "p_value"] == pytest.approx(
        stats.ttest_1samp([3, 6], 0).pvalue
    )
    assert result.loc["variable", "fdr_bh"] == pytest.approx(
        result.loc["variable", "p_value"]
    )
    assert result.loc["variable", "n_donors"] == 2
    assert result.loc["variable", "n_paired_samples"] == 3
    assert np.isnan(result.loc["constant", "p_value"])
    assert summary.loc[0, "n_tested_genes"] == 1
    assert (diagnostic.effective_cells == 1).all()


def test_missing_class_excludes_paired_sample(weighted_data):
    rna, weights = weighted_data
    weights.loc[
        (weights.sample_id == "s2") & (weights.flow_class == "A"), "class_mass"
    ] = 0
    labels, means, samples, donors, diagnostic = weighted_sample_means(rna, weights)
    result, _ = pairwise_donor_de(labels, means, samples, donors, rna.var_names)
    assert result.loc[0, "n_paired_samples"] == 2
    assert result.loc[0, "mean_log_expression_difference"] == 4
    assert not diagnostic.loc[
        (diagnostic.sample_id == "s2") & (diagnostic.flow_class == "A"), "included"
    ].iloc[0]


def test_rejects_misaligned_weights(weighted_data):
    rna, weights = weighted_data
    weights.loc[0, "sample_id"] = "wrong"
    with pytest.raises(ValueError, match="disagree|do not match"):
        weighted_sample_means(rna, weights)


def test_fdr_across_all_class_pairs():
    labels = ["A", "B", "C"]
    sample_means = np.array(
        [
            [[3, 5], [1, 1], [0, 0]],
            [[5, 6], [1, 2], [1, 1]],
            [[7, 9], [2, 1], [2, 2]],
        ],
        dtype=float,
    )
    result, summary = pairwise_donor_de(
        labels,
        sample_means,
        ["s1", "s2", "s3"],
        np.array(["d1", "d2", "d3"]),
        ["g1", "g2"],
    )
    assert len(summary) == 3
    valid = result.p_value.notna()
    np.testing.assert_allclose(
        result.loc[valid, "fdr_bh"],
        stats.false_discovery_control(result.loc[valid, "p_value"]),
    )


def test_notebook_cell_with_trial_inputs(weighted_data, tmp_path):
    rna, weights = weighted_data
    result_dir = tmp_path / "results"
    data_dir = tmp_path / "data"
    result_dir.mkdir()
    data_dir.mkdir()
    rna.write_h5ad(data_dir / "rna.h5ad")
    weights.to_csv(result_dir / "rna_flow_class_weights_all.csv", index=False)
    project = Path(__file__).resolve().parents[1]
    notebook = json.loads(
        (project / "notebooks" / "allen_performance.ipynb").read_text()
    )
    cell = next(
        cell for cell in notebook["cells"] if cell.get("id") == "weighted-de-run"
    )
    namespace = {
        "PROJECT_DIR": project,
        "sys": sys,
        "pd": pd,
        "ad": ad,
        "result_dir": result_dir,
        "data_dir": data_dir,
        "display": lambda _: None,
    }
    exec(compile("".join(cell["source"]), "weighted-de-run", "exec"), namespace)
    assert namespace["de_comparisons"].loc[0, "n_donors"] == 2
    assert (
        namespace["weighted_de"]
        .set_index("gene")
        .loc["variable", "mean_log_expression_difference"]
        == 4.5
    )
