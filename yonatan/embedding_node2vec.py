"""Extension (beyond the course summary): node2vec network embedding + 2D map.

Reads  ../data/lg_film_edges.parquet, ../data/films.parquet, ../data/lg_communities.parquet
Writes ../data/lg_embedding.parquet             film -> 128-d dropped, keeps 2D coords + labels
       ../data/figures/lg_node2vec_map.png      same map, coloured by community vs by genre

Labelled an extension because node2vec is NOT in Summary.pdf; the course-native embedding is
the TF-IDF Vertex-Similarity vectors. We run node2vec on the film-film PROJECTION, not the raw
bipartite graph: node2vec pre-computes O(sum deg^2) second-order transition tables, and a hub
trope of degree 4,300 makes that explode, whereas the projection's degree is bounded (max 221).

Parameter choices (the bullet asks these be justified):
  dimensions=128  enough capacity for 19k nodes, matches common practice; 64 underfits the
                  number of latent themes we already see (~19 communities).
  walk_length=30, num_walks=10  the node2vec-paper defaults; ~5.7M steps = ample skip-gram data.
  p=1             neutral return; no special aversion to backtracking.
  q=0.5           in-out < 1 biases walks OUTWARD (DFS-like) so the embedding encodes community
                  membership / homophily -- what "latent genre" needs -- rather than structural role.
  window=10       skip-gram context; pairs nodes up to 10 steps apart within a walk.
  weighted walks  transitions follow the cosine-similarity edge weights.
"""

import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIG = DATA / "figures"
SEED = 42


def status(line):
    """Append a timestamped checkpoint to ../data/_run_status.txt and stdout (both flushed).
    Lets us watch progress through the slow node2vec sub-phases while stdout is buffered."""
    stamp = f"[{datetime.now():%H:%M:%S}]     n2v: {line}"
    with open(DATA / "_run_status.txt", "a", encoding="utf-8") as f:
        f.write(stamp + "\n")
    print(stamp, flush=True)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import networkx as nx
    import umap
    from node2vec import Node2Vec

    random.seed(SEED)
    np.random.seed(SEED)

    edges = pd.read_parquet(DATA / "lg_film_edges.parquet")
    films = pd.read_parquet(DATA / "films.parquet")
    comm = pd.read_parquet(DATA / "lg_communities.parquet")["community"].to_numpy()
    nf = len(films)

    G = nx.Graph()
    G.add_nodes_from(range(nf))
    G.add_weighted_edges_from(edges[["i", "j", "w"]].itertuples(index=False, name=None))
    print(f"graph            : {G.number_of_nodes():,} films, {G.number_of_edges():,} edges")

    status("precomputing walks (slowest phase; no sub-progress until done)...")
    t = time.time()
    n2v = Node2Vec(G, dimensions=128, walk_length=30, num_walks=10, p=1, q=0.5,
                   weight_key="weight", workers=4, seed=SEED, quiet=True)
    status(f"walks precomputed ({time.time() - t:.0f}s); training skip-gram...")
    t = time.time()
    model = n2v.fit(window=10, min_count=1, seed=SEED, workers=1)   # workers=1 -> deterministic fit
    status(f"skip-gram trained ({time.time() - t:.0f}s)")
    E = np.vstack([model.wv[str(i)] for i in range(nf)])
    print(f"node2vec         : embedding {E.shape}")

    # Save the FULL 128-D vectors (self-describing: row i <-> films[i]) for downstream work.
    np.savez_compressed(DATA / "lg_embedding_128d.npz", vectors=E,
                        films=films["film"].to_numpy())
    print(f"saved 128-D      : {DATA / 'lg_embedding_128d.npz'}  {E.shape}")

    status("reducing to 2D with UMAP...")
    t = time.time()
    Y = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine",
                  random_state=SEED).fit_transform(E)
    status(f"UMAP done ({time.time() - t:.0f}s)")

    # single-label genre for colouring: rarest/most-specific (IMDb order is alphabetical)
    gl = films["genres"].str.split(",")
    matched = films["genres"] != ""
    gfreq = gl[matched].explode().value_counts()
    prim = pd.Series("Unknown", index=films.index)
    prim[matched] = gl[matched].map(lambda L: min(L, key=lambda x: gfreq[x]))
    topg = prim[matched].value_counts().head(10).index.tolist()
    prim_plot = prim.where(prim.isin(topg), "Other")

    out = pd.DataFrame({"film": films["film"], "title": films["title"],
                        "community": comm, "primary_genre": prim,
                        "n2v_x": Y[:, 0], "n2v_y": Y[:, 1]})
    out.to_parquet(DATA / "lg_embedding.parquet", index=False)
    print(f"wrote {DATA / 'lg_embedding.parquet'}")

    # -------- money shot: same map, coloured by community vs by genre --------
    sizes = np.bincount(comm)
    big = list(np.argsort(-sizes)[:12])                     # 12 largest communities get colours
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    for c in big:
        m = comm == c
        axes[0].scatter(Y[m, 0], Y[m, 1], s=2, alpha=.4, linewidths=0,
                        color=plt.cm.tab20(big.index(c) / 11), label=f"C{c} ({sizes[c]:,})")
    m = ~np.isin(comm, big)
    axes[0].scatter(Y[m, 0], Y[m, 1], s=2, alpha=.15, linewidths=0, color="lightgray",
                    label="smaller")
    axes[0].set(xticks=[], yticks=[], title="Coloured by detected community (Louvain)")
    axes[0].legend(markerscale=4, fontsize=7, loc="upper right", ncol=2, framealpha=.9)

    pal = dict(zip(topg + ["Other", "Unknown"],
                   list(plt.cm.tab10(np.linspace(0, 1, 10))) + [(.7, .7, .7, 1), (.9, .9, .9, 1)]))
    for lbl in topg + ["Other", "Unknown"]:
        m = prim_plot.to_numpy() == lbl
        axes[1].scatter(Y[m, 0], Y[m, 1], s=2, alpha=.4, linewidths=0,
                        color=pal[lbl], label=f"{lbl} ({m.sum():,})")
    axes[1].set(xticks=[], yticks=[], title="Coloured by IMDb genre (most-specific)")
    axes[1].legend(markerscale=4, fontsize=7, loc="upper right", ncol=2, framealpha=.9)

    fig.suptitle("node2vec map of films: trope-communities are crisp; IMDb genres are smeared",
                 fontsize=14)
    fig.tight_layout()
    fig.savefig(FIG / "lg_node2vec_map.png", dpi=140)
    print(f"wrote {FIG / 'lg_node2vec_map.png'}")


if __name__ == "__main__":
    main()
