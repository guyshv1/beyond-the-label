"""Step 2: the film-film weighted projection.

Reads  ../data/matrix.npz.zip, ../data/films.parquet
Writes ../data/lg_film_edges.parquet   (i, j, w) undirected, i<j, film indices into films.parquet
       ../data/figures/lg_projection.png

Why not the textbook projection M @ M.T: step 1 showed one trope reaches 4,300 films, so
the raw projection is ~100M edges dominated by films that merely share a cliche. Two
changes fix it. (1) TF-IDF re-weights tropes by rarity, so sharing `shoutout` counts for
almost nothing while sharing `bittersweetending`+`downerending`+... counts. (2) A cosine
k-NN keeps only each film's k strongest links, so the graph stays sparse and every edge
means "genuinely similar trope profile" rather than "both used a common trope".
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from sklearn.neighbors import NearestNeighbors

from common import DATA, FIG, load_matrix, tfidf

K = 15   # neighbours kept per film

# ------------------------------------------------------------------ load & tf-idf

M, films, _ = load_matrix()
nf = M.shape[0]
X = tfidf(M)
print(f"tf-idf vectors   : {X.shape[0]:,} films x {X.shape[1]:,} tropes (L2-normalised)")

# --------------------------------------------------------------------- cosine k-NN

# Rows are unit-length, so cosine distance = 1 - dot; brute force is exact and fits in
# memory when sklearn chunks the 19k x 19k score block.
nn = NearestNeighbors(n_neighbors=K + 1, metric="cosine", algorithm="brute", n_jobs=-1)
nn.fit(X)
dist, idx = nn.kneighbors(X)          # (nf, K+1), first column is the film itself
print(f"cosine k-NN      : k={K}, brute force over {nf:,} films")

# Drop the self column, turn distance into similarity.
rows = np.repeat(np.arange(nf), K)
cols = idx[:, 1:].ravel()
sim = (1.0 - dist[:, 1:]).ravel()

# Symmetrise: keep an undirected edge if either endpoint listed the other (union), with
# i<j so each pair appears once. cosine is symmetric, so the two directed weights of a
# mutual pair are equal -- take max (not sum, which would double mutual edges) and record
# whether the pair was mutual, a stronger similarity signal worth keeping.
lo = np.minimum(rows, cols)
hi = np.maximum(rows, cols)
keep = lo != hi                       # a film can be its own k-NN only via ties; guard anyway
pairs = pd.DataFrame({"i": lo[keep], "j": hi[keep], "w": sim[keep]})
edges = pairs.groupby(["i", "j"], sort=False).agg(w=("w", "max"), mutual=("w", "size"))
edges["mutual"] = edges["mutual"] == 2
edges = edges.reset_index().astype({"i": "int32", "j": "int32"})
print(f"projection graph : {nf:,} films, {len(edges):,} undirected edges "
      f"(avg degree {2 * len(edges) / nf:.1f}, {100 * edges['mutual'].mean():.1f}% mutual)")

# ------------------------------------------------------------------ connectivity

A = sp.coo_matrix((np.r_[edges["w"], edges["w"]],
                   (np.r_[edges["i"], edges["j"]], np.r_[edges["j"], edges["i"]])),
                  shape=(nf, nf)).tocsr()
n_comp, labels = connected_components(A, directed=False)
sizes = np.bincount(labels)
print(f"components       : {n_comp:,}; giant holds {sizes.max():,}/{nf:,} films "
      f"({100 * sizes.max() / nf:.2f}%)")

deg = np.asarray((A > 0).sum(axis=1)).ravel()
print(f"film-film degree : min {deg.min()}, median {int(np.median(deg))}, "
      f"mean {deg.mean():.1f}, max {deg.max()}")
print(f"edge similarity  : median {np.median(edges['w']):.3f}, "
      f"p10 {np.quantile(edges['w'], .1):.3f}, p90 {np.quantile(edges['w'], .9):.3f}")

edges.to_parquet(DATA / "lg_film_edges.parquet", index=False)
print(f"\nwrote {DATA / 'lg_film_edges.parquet'}")

# ------------------------------------------------------------------------ figure

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].hist(edges["w"], bins=60, color="#2b6cb0", alpha=.8)
axes[0].set(xlabel="edge weight (cosine similarity)", ylabel="edges",
            title="Projection edge weights")
vals, counts = np.unique(deg, return_counts=True)
axes[1].scatter(vals, counts, s=10, color="#c53030", alpha=.6)
axes[1].set(xscale="log", yscale="log", xlabel="degree", ylabel="films",
            title=f"Film-film degree (union of k={K} NN)")
axes[1].grid(True, which="both", ls=":", alpha=.4)
fig.suptitle("Film-film weighted projection (TF-IDF cosine k-NN)", fontsize=13)
fig.tight_layout()
fig.savefig(FIG / "lg_projection.png", dpi=130)
print(f"wrote {FIG / 'lg_projection.png'}")

# spot-check: nearest neighbours of a well-known film
probe = films.index[films["title"] == "The Dark Knight"]
if len(probe):
    p = int(probe[0])
    nbrs = idx[p, 1:6]
    print(f"\nsanity: nearest to {films.loc[p, 'title']!r} -> "
          + ", ".join(f"{films.loc[n, 'title'] or films.loc[n, 'film']}" for n in nbrs))
