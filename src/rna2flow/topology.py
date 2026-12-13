"""Persistent homology comparison of real and generated flow."""

from __future__ import annotations

import numpy as np
import pandas as pd
from gudhi.point_cloud.dtm import DistanceToMeasure
from gudhi.wasserstein import wasserstein_distance
from gudhi.weighted_rips_complex import WeightedRipsComplex
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist


def farthest_point_sample(
    X: np.ndarray, n: int, rng: np.random.Generator
) -> np.ndarray:
    """Farthest-point sampling indices."""
    n = min(n, len(X))
    idx = np.empty(n, dtype=int)
    idx[0] = rng.integers(len(X))
    d = np.linalg.norm(X - X[idx[0]], axis=1)
    for i in range(1, n):
        idx[i] = int(np.argmax(d))
        d = np.minimum(d, np.linalg.norm(X - X[idx[i]], axis=1))
    return idx


def h0_diagram(X: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """H0 bars of the DTM-weighted Rips filtration via MST (matches GUDHI)."""
    w = np.asarray(weights, dtype=np.float64)
    E = cdist(X, X)
    E += w[:, None] + w[None, :]
    np.maximum(E, 2 * np.maximum(w[:, None], w[None, :]), out=E)
    E += 1e-12  # scipy drops zero-weight edges
    np.fill_diagonal(E, 0)
    mst = minimum_spanning_tree(E).tocoo()
    order = np.argsort(mst.data, kind="stable")
    parent = np.arange(len(X))
    birth = 2 * w

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    bars = []
    for k in order:
        a, b = find(mst.row[k]), find(mst.col[k])
        if birth[a] > birth[b]:
            a, b = b, a
        if mst.data[k] > birth[b]:
            bars.append((birth[b], mst.data[k]))
        parent[b] = a
    return np.array(bars) if bars else np.empty((0, 2))


def persistence_diagrams(
    X: np.ndarray,
    n_landmarks: int = 250,
    dtm_mass: float = 0.005,
    max_dim: int = 1,
    max_filtration: float | None = None,
    sampling: str = "fps",
    rng: np.random.Generator | None = None,
) -> dict[int, np.ndarray]:
    """DTM-weighted Rips diagrams {dim: bars}; H0 on all points, H1 on landmarks."""
    rng = rng or np.random.default_rng(0)
    X = np.asarray(X, dtype=np.float64)
    k = max(2, round(dtm_mass * len(X)))
    dtm = DistanceToMeasure(k, q=2).fit(X)
    out = {0: h0_diagram(X, dtm.transform(X))}
    if max_dim < 1:
        return out
    if sampling == "fps":
        lm = farthest_point_sample(X, n_landmarks, rng)
    else:
        lm = rng.choice(len(X), min(n_landmarks, len(X)), replace=False)
    L = X[lm]
    # landmark weights from the full cloud
    weights = dtm.transform(L)
    D = cdist(L, L)
    kw = {} if max_filtration is None else {"max_filtration": max_filtration}
    st = WeightedRipsComplex(
        distance_matrix=D, weights=weights, **kw
    ).create_simplex_tree(max_dimension=max_dim + 1)
    st.compute_persistence()
    for dim in range(1, max_dim + 1):
        dg = st.persistence_intervals_in_dimension(dim)
        dg = dg[np.isfinite(dg[:, 1])] if len(dg) else np.empty((0, 2))
        out[dim] = dg
    return out


def diagram_distance(a: np.ndarray, b: np.ndarray, order: float = 1.0) -> float:
    """Wasserstein distance between diagrams."""
    return float(wasserstein_distance(a, b, order=order, internal_p=np.inf))


def top_bars(dgm: np.ndarray, k: int) -> np.ndarray:
    """The k most persistent bars."""
    if len(dgm) <= k:
        return dgm
    pers = dgm[:, 1] - dgm[:, 0]
    return dgm[np.argsort(pers)[-k:]]


def compare_sample(
    real: np.ndarray,
    generated: np.ndarray,
    other_real: np.ndarray | None = None,
    n_cells: int = 2000,
    n_repeats: int = 10,
    top_k: int = 8,
    scale_free: bool = False,
    seed: int = 0,
    **ph_kwargs,
) -> dict[str, dict[str, float]]:
    """Diagram distances to generated, floor and other-donor clouds over repeats."""
    rng = np.random.default_rng(seed)
    acc: dict[str, list[dict[str, float]]] = {"gen": [], "floor": [], "other_donor": []}

    def prep(Z):
        Z = np.asarray(Z, dtype=np.float64)
        if scale_free:
            # unit RMS distance to centroid
            Z = (Z - Z.mean(0)) / np.sqrt(((Z - Z.mean(0)) ** 2).sum(1).mean())
        return persistence_diagrams(Z, rng=rng, **ph_kwargs)

    def metrics(a, b):
        m = {
            "H0_top": diagram_distance(top_bars(a[0], top_k), top_bars(b[0], top_k)),
            "H0_all": diagram_distance(a[0], b[0], order=2.0),
        }
        if 1 in a:
            m["H1_top"] = diagram_distance(top_bars(a[1], top_k), top_bars(b[1], top_k))
        return m

    def draw(Z, n):
        return Z[rng.choice(len(Z), min(n, len(Z)), replace=False)]

    for _ in range(n_repeats):
        perm = rng.permutation(len(real))
        half = min(n_cells, len(real) // 2)
        dra = prep(real[perm[:half]])
        drb = prep(real[perm[half : 2 * half]])
        dg = prep(draw(generated, half))
        acc["gen"].append(metrics(dra, dg))
        acc["floor"].append(metrics(dra, drb))
        if other_real is not None:
            acc["other_donor"].append(metrics(dra, prep(draw(other_real, half))))
    out = {}
    for key, reps in acc.items():
        if reps:
            out[key] = {m: float(np.mean([r[m] for r in reps])) for m in reps[0]}
            out[key] |= {
                f"{m}_sd": float(np.std([r[m] for r in reps], ddof=1)) for m in reps[0]
            }
    return out


def normalized_score(
    result: dict[str, dict[str, float]], metric: str = "H0_top"
) -> float:
    """(gen - floor) / (other_donor - floor)."""
    g, f, o = (result[c][metric] for c in ("gen", "floor", "other_donor"))
    return (g - f) / (o - f) if o > f else float("nan")


# plotting

REAL_C, GEN_C, FLOOR_C, OTHER_C = "#257de0", "#f47230", "#9a9a9a", "#00b894"


def plot_diagrams(real_dgms, gen_dgms, title="", dims=(0, 1), top_k=None, path=None):
    """Real vs generated persistence diagrams, one panel per dimension."""
    import matplotlib.pyplot as plt

    dims = [d for d in dims if d in real_dgms and d in gen_dgms]
    fig, axes = plt.subplots(
        1, len(dims), figsize=(4.6 * len(dims), 4.4), squeeze=False
    )
    for ax, d in zip(axes[0], dims):
        hi = max(
            [1e-9] + [dg[:, 1].max() for dg in (real_dgms[d], gen_dgms[d]) if len(dg)]
        )
        ax.plot([0, hi], [0, hi], color="#cccccc", lw=1, zorder=0)
        for dg, c, lab, mk in (
            (real_dgms[d], REAL_C, "real", "o"),
            (gen_dgms[d], GEN_C, "generated", "^"),
        ):
            if not len(dg):
                continue
            ax.scatter(dg[:, 0], dg[:, 1], s=6, alpha=0.35, color=c, marker=mk, lw=0)
            if top_k:
                t = top_bars(dg, top_k)
                ax.scatter(
                    t[:, 0],
                    t[:, 1],
                    s=46,
                    color=c,
                    marker=mk,
                    edgecolor="white",
                    lw=0.6,
                    label=f"{lab} (top {top_k})",
                )
            else:
                ax.scatter([], [], color=c, marker=mk, label=lab)
        ax.set(
            xlabel="birth",
            ylabel="death",
            title=f"H{d}",
            xlim=(0, hi * 1.03),
            ylim=(0, hi * 1.03),
        )
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle(title)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=160, bbox_inches="tight")
    return fig


def results_table(results: dict[str, dict[str, dict[str, float]]]) -> pd.DataFrame:
    """Flatten {sample_id: compare_sample output} to a long table."""
    rows = []
    for sid, res in results.items():
        for comp, vals in res.items():
            for m, v in vals.items():
                if m.endswith("_sd"):
                    continue
                rows.append(
                    {
                        "sample_id": sid,
                        "comparison": comp,
                        "metric": m,
                        "mean": v,
                        "sd": vals.get(f"{m}_sd", np.nan),
                    }
                )
    return pd.DataFrame(rows)


def plot_sample_comparison(table, metric="H0_top", title="", path=None):
    """Bars per sample: floor, generated, other donor (+/- sd)."""
    import matplotlib.pyplot as plt

    t = table[table.metric == metric]
    sids = list(dict.fromkeys(t.sample_id))
    comps = [c for c in ("floor", "gen", "other_donor") if c in set(t.comparison)]
    colors = {"floor": FLOOR_C, "gen": GEN_C, "other_donor": OTHER_C}
    names = {
        "floor": "floor (real vs real)",
        "gen": "generated",
        "other_donor": "other donor",
    }
    width = 0.8 / len(comps)
    fig, ax = plt.subplots(figsize=(max(5, 0.9 * len(sids) + 2), 3.8))
    x = np.arange(len(sids))
    for i, c in enumerate(comps):
        sub = t[t.comparison == c].set_index("sample_id").reindex(sids)
        ax.bar(
            x + (i - (len(comps) - 1) / 2) * width,
            sub["mean"],
            width * 0.92,
            yerr=sub["sd"],
            capsize=2,
            color=colors[c],
            label=names[c],
            error_kw={"lw": 0.8},
        )
    ax.set_xticks(x, sids, rotation=45, ha="right", fontsize=8)
    ax.set(ylabel=f"{metric} diagram distance (lower = closer to real)", title=title)
    ax.legend(frameon=False, fontsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=160, bbox_inches="tight")
    return fig


def plot_sweep(
    levels,
    gen,
    floor,
    gen_sd=None,
    floor_sd=None,
    xlabel="condition",
    metric="H0_top",
    title="",
    path=None,
):
    """Distance vs sweep level with the floor as a band."""
    import matplotlib.pyplot as plt

    levels, gen, floor = map(np.asarray, (levels, gen, floor))
    fig, ax = plt.subplots(figsize=(5, 3.6))
    fsd = np.zeros_like(floor) if floor_sd is None else np.asarray(floor_sd)
    ax.fill_between(
        levels,
        floor - fsd,
        floor + fsd,
        color=FLOOR_C,
        alpha=0.25,
        lw=0,
        label="floor ± SD",
    )
    ax.plot(levels, floor, color=FLOOR_C, lw=1)
    ax.errorbar(
        levels,
        gen,
        yerr=gen_sd,
        color=GEN_C,
        marker="o",
        ms=4,
        capsize=2,
        label="generated",
    )
    ax.set(xlabel=xlabel, ylabel=f"{metric} distance", title=title)
    ax.legend(frameon=False, fontsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=160, bbox_inches="tight")
    return fig
