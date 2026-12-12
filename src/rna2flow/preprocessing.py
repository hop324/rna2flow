"""Memory-conscious preprocessing for sparse RNA counts."""

import numpy as np
from scipy import sparse


def normalize_log1p_sparse(adata, target_sum=1e4, chunk_size=1000):
    """Normalize CSR rows and log their nonzeros in place, without a counts copy.

    Start from raw counts. Zero-count cells stay zero; the original counts should
    remain in the input file rather than a second in-memory AnnData layer.
    """
    if "log1p" in adata.uns:
        raise ValueError("Data already have log1p metadata; reload raw counts first.")
    if not sparse.issparse(adata.X):
        raise TypeError("Expected a sparse count matrix.")
    if chunk_size <= 0 or not np.isfinite(target_sum) or target_sum <= 0:
        raise ValueError("chunk_size and target_sum must be positive.")

    adata.X = adata.X.tocsr().astype(np.float32, copy=False)
    X = adata.X
    X.sum_duplicates()
    totals = np.asarray(X.sum(axis=1)).ravel()
    factors = np.divide(
        np.float32(target_sum),
        totals,
        out=np.zeros_like(totals),
        where=totals > 0,
    )
    for start in range(0, X.shape[0], chunk_size):
        end = min(start + chunk_size, X.shape[0])
        lo, hi = X.indptr[start], X.indptr[end]
        values = X.data[lo:hi]
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Counts must be finite and nonnegative.")
        values *= np.repeat(factors[start:end], np.diff(X.indptr[start : end + 1]))
        np.log1p(values, out=values)
        if not np.isfinite(values).all():
            raise ValueError("Normalization produced nonfinite values.")
    adata.uns["log1p"] = {"base": None}
