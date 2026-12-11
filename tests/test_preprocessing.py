import anndata as ad
import numpy as np
import pytest
from scipy import sparse

from rna2flow.preprocessing import normalize_log1p_sparse


def test_sparse_normalization_with_empty_row():
    counts = np.array([[1, 0, 3], [0, 0, 0], [2, 2, 0]], dtype=np.uint16)
    adata = ad.AnnData(sparse.csr_matrix(counts))
    totals = counts.sum(axis=1, keepdims=True)
    expected = np.log1p(np.divide(
        counts * 10000.0, totals,
        out=np.zeros_like(counts, dtype=float), where=totals > 0,
    ))
    normalize_log1p_sparse(adata, chunk_size=2)
    np.testing.assert_allclose(adata.X.toarray(), expected, rtol=1e-6)
    assert sparse.isspmatrix_csr(adata.X)
    assert adata.X.dtype == np.float32
    assert not adata.layers
    with pytest.raises(ValueError, match="reload raw counts"):
        normalize_log1p_sparse(adata)


def test_rejects_invalid_counts():
    adata = ad.AnnData(sparse.csr_matrix([[1.0, -1.0]]))
    with pytest.raises(ValueError, match="finite and nonnegative"):
        normalize_log1p_sparse(adata)
