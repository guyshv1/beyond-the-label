"""Stage 2: apply the exclusions and build the analysis artifacts.

Reads  data/films_raw.parquet, data/edges_raw.parquet   (run build_raw_table.py first)
Writes data/films.parquet    one row per kept film, aligned to the matrix rows
       data/edges.parquet    surviving (film, trope) pairs
       data/tropes.parquet   surviving vocabulary with document frequencies
       data/matrix.npz       sparse binary film x trope matrix + labels

Film-level exclusions were decided in stage 1; this only prunes and reshapes.
Justification for each threshold is in SUMMARY.md.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

OUT = Path("data")
MIN_DF = 3      # a trope in one or two films connects nothing
MIN_TROPES = 5

# Split on the boundaries the slug's CamelCase already encodes (ABCsOf -> ABCs|Of).
SLUG_SPLIT = re.compile(
    r"(?<=[a-z])(?=[A-Z])|(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])"
    r"|(?<=[A-Z])(?=[A-Z][a-z])")

# A trailing year is TVTropes' disambiguator (TheRaid1954), not part of the name.
SLUG_YEAR = re.compile(r"((?:18|19|20)\d{2})$")


def slug_to_name(slug):
    """Readable name for a film that never matched IMDb. Display only."""
    stem = SLUG_YEAR.sub("", slug) or slug      # keep bare years (eg "1917")
    return " ".join(w for w in SLUG_SPLIT.split(stem) if w) or slug

raw = pd.read_parquet(OUT / "films_raw.parquet")
edges = pd.read_parquet(OUT / "edges_raw.parquet")
print(f"raw            : {len(raw):,} pages, {len(edges):,} edges")

# Canonicalising names means a film that listed both Tagline and TagLine now holds the
# same trope twice. Collapse before anything counts: the matrix is binary, and the
# duplicates would inflate per-film counts and float films over the trope floor.
n = len(edges)
edges = edges.drop_duplicates(["film", "trope"])
print(f"  folded dups  : -{n - len(edges):,} duplicate (film, trope) pairs")

films = raw[raw["kept"]].copy()
print(f"film exclusions: -{len(raw) - len(films):,} "
      f"({', '.join(f'{n} {r}' for r, n in raw.loc[~raw['kept'], 'drop_reason'].value_counts().items())})")
edges = edges[edges["film"].isin(set(films["film"]))]

# Rarity cut, after folding: folding lifts ~1,600 tropes out of the "<3 films" bin, so
# cutting first would delete tropes that only look rare.
df_count = edges.groupby("trope")["film"].nunique()
vocab = set(df_count[df_count >= MIN_DF].index)
edges = edges[edges["trope"].isin(vocab)]
print(f"trope pruning  : {len(df_count):,} -> {len(vocab):,} types (df >= {MIN_DF}), "
      f"{len(edges):,} edges remain")

# Pruning can push a film back under the floor, so re-check it.
n = edges.groupby("film").size()
survivors = set(n[n >= MIN_TROPES].index)
late = set(films["film"]) - survivors
if late:
    films = films[films["film"].isin(survivors)]
    edges = edges[edges["film"].isin(survivors)]
    print(f"  re-check     : -{len(late):,} films fell under {MIN_TROPES} tropes after pruning")

films = films.sort_values("film").reset_index(drop=True)

# films.iloc[i] is matrix row i; downstream code depends on it.
labels = sorted(vocab & set(edges["trope"]))
row = {f: i for i, f in enumerate(films["film"])}
col = {t: i for i, t in enumerate(labels)}
M = sp.csr_matrix(
    (np.ones(len(edges), dtype=np.int8),
     (edges["film"].map(row).to_numpy(), edges["trope"].map(col).to_numpy())),
    shape=(len(films), len(labels)))
M.sum_duplicates()
M.data[:] = 1                      # incidence, not counts

films["n_tropes"] = M.getnnz(axis=1)

# Unmatched films have an empty title and would render as blank rows downstream.
# tconst stays empty, so IMDb-only filters are unaffected.
unmatched = films["title"] == ""
films["title_source"] = np.where(unmatched, "tvtropes_slug", "imdb")
films.loc[unmatched, "title"] = films.loc[unmatched, "film"].map(slug_to_name)
print(f"title fallback : {int(unmatched.sum()):,} unmatched films named from their slug")

assert (films["title"].str.strip() != "").all(), "a film would render with no name"

assert (films["n_tropes"].to_numpy() == M.getnnz(axis=1)).all()
assert films["film"].is_unique
assert (films["n_tropes"] >= MIN_TROPES).all(), "a kept film is under the trope floor"
matched = films[films["tconst"] != ""]
assert not matched["tconst"].duplicated().any(), "two films share one IMDb id"

tropes = pd.DataFrame({"trope": labels,
                       "n_films": M.getnnz(axis=0),
                       "frac_films": M.getnnz(axis=0) / len(films)})

films.to_parquet(OUT / "films.parquet", index=False)
edges[["film", "trope"]].to_parquet(OUT / "edges.parquet", index=False)
tropes.to_parquet(OUT / "tropes.parquet", index=False)
np.savez_compressed(OUT / "matrix.npz", data=M.data, indices=M.indices, indptr=M.indptr,
                    shape=M.shape, films=films["film"].to_numpy(dtype=object),
                    tropes=np.array(labels, dtype=object))

print(f"\n{M.shape[0]:,} films x {M.shape[1]:,} tropes, {M.nnz:,} edges "
      f"(density {100 * M.nnz / M.shape[0] / M.shape[1]:.3f}%)")
print(f"IMDb metadata  : {len(matched):,} films ({100 * len(matched) / len(films):.1f}%)")
print(f"median tropes  : {int(films['n_tropes'].median())}, "
      f"max {films['n_tropes'].max()} ({films.loc[films['n_tropes'].idxmax(), 'film']})")
print(f"commonest trope: {tropes.loc[tropes['n_films'].idxmax(), 'trope']} "
      f"in {100 * tropes['frac_films'].max():.1f}% of films")