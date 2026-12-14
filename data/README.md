# Data files

Large raw and generated data files are intentionally not bundled in the code submission.
The pipeline expects this directory to contain the following artifacts.

## Produced by Itamar's preprocessing

- `films.parquet` - cleaned film metadata, aligned to matrix rows
- `edges.parquet` - retained `(film, trope)` pairs
- `tropes.parquet` - trope vocabulary and document frequencies
- `matrix.npz` - sparse film-by-trope matrix and row/column labels

Optional raw/intermediate files include `films_raw.parquet`, `edges_raw.parquet`, and the
crawler's `movie_tropes.json`.

## Produced by Yonatan's pipeline

- `lg_film_edges.parquet`
- `lg_communities.parquet`
- `lg_community_names.csv`
- `lg_embedding.parquet`
- `lg_embedding_128d.npz`
- `films.npy` - film identifiers aligned to the vector rows
- `vectors.npy` - 128-dimensional movie vectors

The Streamlit recommender directly requires `films.npy`, `vectors.npy`, `films.parquet`,
`edges.parquet`, and `tropes.parquet`.

