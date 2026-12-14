"""Shared helpers for the latent-genre pipeline.

One place to (a) load Itamar's matrix aligned to its metadata, (b) build the TF-IDF film
vectors, (c) load the film-film projection as a graph, (d) seed igraph for reproducible
Louvain, and (e) rank a community's distinctive tropes. Every stage imports from here so
the loading/weighting logic lives in exactly one file.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIG = DATA / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def load_matrix():
    """(M, films, tropes): csr film x trope incidence + aligned metadata frames. Row i of M
    is films.iloc[i]; column j is tropes.iloc[j]. (matrix.npz was renamed .zip for transfer.)"""
    mat = DATA / "matrix.npz.zip"                           # renamed for transfer...
    if not mat.exists():
        mat = DATA / "matrix.npz"                           # ...but accept the plain name too
    z = np.load(mat, allow_pickle=True)
    M = sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    M.data[:] = 1                                            # incidence, not counts
    films = pd.read_parquet(DATA / "films.parquet")
    tropes = pd.read_parquet(DATA / "tropes.parquet")
    assert (films["film"].to_numpy() == z["films"]).all(), "films.parquet misaligned with matrix rows"
    assert (tropes["trope"].to_numpy() == z["tropes"]).all(), "tropes.parquet misaligned with matrix cols"
    return M, films, tropes


def tfidf(M):
    """L2-normalised TF-IDF film vectors: IDF downweights ubiquitous tropes, and L2 makes
    the dot product equal cosine similarity."""
    from sklearn.feature_extraction.text import TfidfTransformer
    from sklearn.preprocessing import normalize
    return normalize(TfidfTransformer(norm=None).fit_transform(M), norm="l2", axis=1).tocsr()


def load_graph():
    """(g, edges): the film-film projection as a weighted igraph Graph, plus the edge frame."""
    import igraph as ig
    edges = pd.read_parquet(DATA / "lg_film_edges.parquet")
    g = ig.Graph(n=int(edges[["i", "j"]].max().max()) + 1,
                 edges=list(zip(edges["i"], edges["j"])))
    g.es["weight"] = edges["w"].to_numpy()
    return g, edges


def seed_igraph(seed=42):
    """Pin igraph's RNG so Louvain (which visits nodes in random order) is reproducible."""
    import random
    import igraph as ig
    random.seed(seed)
    ig.set_random_number_generator(random)


def top_tropes(M, tropes, rows, k=1):
    """Top-k distinctive trope NAMES for a set of film rows, ranked by lift =
    P(trope | these films) / P(trope overall). Keeps tropes in >=15% of the subset and in
    >=20 films overall; if none qualify (tiny communities) returns the single highest-lift
    trope so there is always a label."""
    overall = tropes["frac_films"].to_numpy()
    freq = np.asarray(M[rows].mean(axis=0)).ravel()
    lift = np.divide(freq, overall, out=np.zeros_like(freq), where=overall > 0)
    ok = (freq >= 0.15) & (tropes["n_films"].to_numpy() >= 20)
    if not ok.any():
        return [tropes.iloc[int(lift.argmax())]["trope"]]
    return tropes.loc[ok].assign(_lift=lift[ok]).nlargest(k, "_lift")["trope"].tolist()
