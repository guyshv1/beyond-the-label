# Final data snapshot

The repository includes the final **22,710-film** snapshot recovered from
`guyshv1/Guy_Recommender` at commit `d9accab9ab864b3923a125a1e81d34fbb691e2da`.
It contains film metadata, film–trope edges, trope frequencies, the sparse matrix,
128-dimensional embeddings, community labels and UMAP coordinates.

The film ordering in `films.parquet`, `films.npy`, `matrix.npz` and `vectors.npy`
was checked for alignment. The original 19,017-film metadata and intermediate
22,722-film bundle were not used. Run `python guy/check_vector_mapping.py` to verify.

## Sources

- TVTropes: community-provided narrative annotations, collected by the team crawler.
- IMDb: film identifiers, titles, years, ratings, vote counts and genres.
- MovieLens / GroupLens: external behavioral evaluation dataset, acquired separately.

These providers retain their respective data rights and terms; this repository does
not apply a new license to their data. The historical raw TVTropes crawl and original
IMDb dump are not included. A new crawl or newer IMDb dump can produce different results.

The interface runs from the included artifacts without a crawl or retraining.
Full MovieLens evaluation additionally requires `ratings.csv` and `links.csv` from
MovieLens 32M in `movieLens/`. Aggregate historical result tables and figures are in
`output/`; per-user rating and holdout data are not redistributed here.
