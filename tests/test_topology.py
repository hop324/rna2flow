import numpy as np
import pytest

gudhi = pytest.importorskip("gudhi")
from gudhi.weighted_rips_complex import WeightedRipsComplex
from scipy.spatial.distance import cdist

from rna2flow.topology import compare_sample, diagram_distance, h0_diagram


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
