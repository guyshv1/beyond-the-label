"""Step 1: build and characterise the bipartite film <-> trope graph.

Reads  ../data/matrix.npz.zip, ../data/films.parquet, ../data/tropes.parquet
Writes ../data/figures/lg_degree_dist.png

The graph has two vertex kinds -- films and tropes -- and every edge joins one film to
one trope ("this film uses this trope"). No film-film or trope-trope edge exists; that
structure is what later steps build by projection. This step just constructs the graph
and reports the properties that decide how the projection has to be done (the degree
skew in particular).
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from common import FIG, load_matrix

# ------------------------------------------------------------------ load & align

M, films, tropes = load_matrix()

nf, nt = M.shape
print(f"incidence matrix : {nf:,} films x {nt:,} tropes, {M.nnz:,} edges "
      f"(density {100 * M.nnz / nf / nt:.3f}%)")

# ------------------------------------------------- degrees straight from the matrix

# Cheaper and exact from the matrix; no need to walk the graph object for these.
film_deg = np.asarray(M.getnnz(axis=1)).ravel()     # tropes per film
trope_deg = np.asarray(M.getnnz(axis=0)).ravel()    # films per trope

print("\nfilm degree  (tropes/film) : "
      f"min {film_deg.min()}, median {int(np.median(film_deg))}, "
      f"mean {film_deg.mean():.1f}, max {film_deg.max()}")
print("trope degree (films/trope) : "
      f"min {trope_deg.min()}, median {int(np.median(trope_deg))}, "
      f"mean {trope_deg.mean():.1f}, max {trope_deg.max()}")

top_t = tropes.assign(deg=trope_deg).nlargest(10, "deg")[["trope", "deg"]]
print("\nhighest-degree tropes (the projection hazard):")
for _, r in top_t.iterrows():
    print(f"  {r['trope']:22} in {r['deg']:,} films ({100 * r['deg'] / nf:.1f}%)")

# ---------------------------------------------------------- the bipartite graph

# Namespace the two node sets so a film and a trope can never collide on a string key.
B = nx.Graph()
B.add_nodes_from(("f:" + films["film"]).to_numpy(), bipartite=0)
B.add_nodes_from(("t:" + tropes["trope"]).to_numpy(), bipartite=1)
coo = M.tocoo()
B.add_edges_from(zip("f:" + films["film"].to_numpy()[coo.row],
                     "t:" + tropes["trope"].to_numpy()[coo.col]))
print(f"\nnetworkx graph   : {B.number_of_nodes():,} nodes "
      f"({nf:,} film + {nt:,} trope), {B.number_of_edges():,} edges")
assert nx.is_bipartite(B)
print("  bipartite check: passed")

# ------------------------------------------------------------------ connectivity

# Block adjacency [[0, M], [M.T, 0]] over films then tropes; connected_components on it
# is far faster than nx on 42k nodes.
A = sp.bmat([[None, M], [M.T, None]], format="csr")
n_comp, labels = connected_components(A, directed=False)
sizes = np.bincount(labels)
giant = sizes.max()
film_lbl = labels[:nf]
print(f"\ncomponents       : {n_comp:,}; giant holds {giant:,}/{nf + nt:,} nodes "
      f"({100 * giant / (nf + nt):.2f}%)")
print(f"  films off giant: {int((film_lbl != sizes.argmax()).sum()):,}")

# ------------------------------------------------------------------------ figure

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, deg, title, c in ((axes[0], film_deg, "Film degree (tropes per film)", "#2b6cb0"),
                          (axes[1], trope_deg, "Trope degree (films per trope)", "#c53030")):
    vals, counts = np.unique(deg, return_counts=True)
    ax.scatter(vals, counts, s=8, color=c, alpha=.6)
    ax.set(xscale="log", yscale="log", xlabel="degree", ylabel="number of nodes", title=title)
    ax.grid(True, which="both", ls=":", alpha=.4)
fig.suptitle("Bipartite film<->trope graph: degree distributions", fontsize=13)
fig.tight_layout()
fig.savefig(FIG / "lg_degree_dist.png", dpi=130)
print(f"\nwrote {FIG / 'lg_degree_dist.png'}")

# A one-trope-in-a-third-of-films hub means the naive film-film projection M @ M.T would
# turn that trope alone into a ~{k}-clique; the next step re-weights (TF-IDF) and sparsifies
# (k-NN) instead of projecting raw.
hub = trope_deg.max()
print(f"\nnote: densest trope touches {hub:,} films -> naive projection makes a "
      f"{hub:,}-node clique (~{hub * (hub - 1) // 2:,} edges) from one trope alone.")
