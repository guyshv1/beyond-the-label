# Latent-genre modeling (Problem 1)

Turns Itamar's film×trope matrix into "hidden genre" structure: build the bipartite graph,
project it to a film–film similarity graph, detect communities, embed the films, and show the
communities cut across IMDb genres.

## Requirements
Python 3, and: `numpy pandas scipy scikit-learn matplotlib networkx igraph leidenalg
node2vec gensim umap-learn plotly`. (pyarrow ≥ 25 is needed to read the parquets.)

## Input data (from Itamar, place in `../data/`)
- `matrix.npz` (or `matrix.npz.zip`) — sparse film×trope incidence matrix (np.savez archive; the loader accepts either name)
- `films.parquet` — film metadata (title, year, rating, votes, genres, …), row-aligned to the matrix
- `tropes.parquet` — trope vocabulary with document frequencies, column-aligned to the matrix
- `edges_raw.parquet` — (only for `interactive_genre_map.py`) film, trope, `trope_raw` CamelCase names

## Run order
Run from this folder. `python run_all.py` runs steps 1–6 in order, or run each individually:

| # | Script | Task | Reads → Writes |
|---|--------|------|----------------|
| 1 | `build_graph.py` | build bipartite graph | matrix → `figures/lg_degree_dist.png` |
| 2 | `project_films.py` | film–film weighted projection (TF-IDF cosine k-NN) | matrix → `lg_film_edges.parquet`, `figures/lg_projection.png` |
| 3 | `communities.py` | Louvain communities + modularity + cross-genre evaluation + PageRank | edges, matrix → `lg_communities.parquet`, `lg_community_profile.md`, 2 figures |
| 4 | `resolution_tuning.py` | Louvain resolution (γ) sweep | edges → `figures/lg_resolution.png` |
| 5 | `name_communities.py` | assign human names to the communities | communities, matrix → `lg_community_names.csv`, `lg_community_named.md` |
| 6 | `embedding_node2vec.py` | node2vec embedding → UMAP 2D + the money-shot viz | edges, communities → `lg_embedding.parquet`, `lg_embedding_128d.npz`, `figures/lg_node2vec_map.png` |

`common.py` holds the shared helpers (load the matrix, TF-IDF, load the graph, seed igraph,
rank a community's tropes) that every step imports — so that logic lives in one place.

## The movie vectors (for the recommender)

**`embedding_node2vec.py` (step 6) is the code that produces the movie vectors.** It runs
node2vec on the film–film projection and writes the 128-D embedding to
`lg_embedding_128d.npz` (members: `vectors` (N×128 float32) + `films` (N,), row i ↔ film i).

`export_handoff.py` then unpacks that npz into the two files the recommender loads:

```
python run_all.py          # steps 1-6 -> lg_embedding_128d.npz
python export_handoff.py   # -> data/vectors.npy, data/films.npy (+ handoff/ bundle)
```

- `vectors.npy` — (N × 128) the node2vec movie embedding, float32
- `films.npy`   — (N,) film ids, **row-aligned** to vectors.npy

The recommender loads `data/vectors.npy` + `data/films.npy` and ranks by cosine similarity.
`export_handoff.py` asserts row i of `films.parquet` == row i of `vectors.npy` before writing,
so the alignment `check_vector_mapping.py` verifies is guaranteed by construction.

## Extras (optional, not part of the required pipeline)
- `export_handoff.py` — extract `vectors.npy`/`films.npy` for the recommender (see above)
- `figure_community_map.py` — single-panel community map with names on the islands
- `interactive_genre_map.py` — interactive HTML map: search, votes filter, per-community genre panel
- `compare_leiden.py` — Louvain vs Leiden robustness check (internal-disconnection test)
- `interactive_map.py` — self-contained zoomable HTML map with a votes-filter slider
- `community_view.py [community_id]` — genre bar + sortable film table for one community

## Notes
- **Reproducibility:** Louvain is seeded (`seed_igraph(42)`), so the partition is stable across
  runs on the same data. The exact community count and modularity depend on the input matrix
  (≈17 communities, Q ≈ 0.46 on the current set). node2vec is only approximately reproducible.
- **`name_communities.py` hardcodes names by community *number***. Those numbers come from the
  seeded Louvain run; if the data, projection, or seed changes, the numbers are reassigned — so
  re-check (re-curate) the `NAMES` dict against `lg_community_profile.md`. Any community left out
  of `NAMES` falls back to its top trope and prints a warning.
- node2vec runs on the **projection**, not the raw bipartite graph (the hub-trope degree makes
  node2vec's second-order precompute intractable) — a deliberate, documented choice.
