from pathlib import Path
import pandas as pd


# --------------------------------------------------
# Paths
# --------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
MOVIELENS_DIR = ROOT / "movieLens"

FILMS_PATH = DATA_DIR / "films.parquet"
LINKS_PATH = MOVIELENS_DIR / "links.csv"


# --------------------------------------------------
# Load data
# --------------------------------------------------
print("Loading data...")

films = pd.read_parquet(FILMS_PATH)

links = pd.read_csv(
    LINKS_PATH,
    dtype={
        "movieId": "int64",
        "imdbId": "Int64",
        "tmdbId": "Int64"
    }
)

print("films.parquet shape:", films.shape)
print("MovieLens links.csv shape:", links.shape)


# --------------------------------------------------
# Basic checks
# --------------------------------------------------
print("\n--- Basic checks ---")

print("films.parquet columns:")
print(films.columns.tolist())

print("\nlinks.csv columns:")
print(links.columns.tolist())

print("\nMissing IMDb IDs in MovieLens:",
      links["imdbId"].isna().sum())



# --------------------------------------------------
# Convert MovieLens IMDb ID -> IMDb tconst
#
# Example:
# 114709 -> tt0114709
# --------------------------------------------------
links["tconst"] = links["imdbId"].apply(
    lambda x: f"tt{int(x):07d}" if pd.notna(x) else pd.NA
)


print("\nExample MovieLens IMDb conversion:")
print(
    links[["movieId", "imdbId", "tconst"]]
    .head(10)
    .to_string(index=False)
)

# --------------------------------------------------
# Check valid IMDb tconst values
# --------------------------------------------------
print("\n--- IMDb tconst check ---")

# Normalize tconst as text
films["tconst"] = films["tconst"].astype("string").str.strip()

# A valid IMDb title ID looks like tt + digits
valid_tconst_mask = films["tconst"].str.match(
    r"^tt\d+$",
    na=False
)

films_valid = films[valid_tconst_mask].copy()
films_no_tconst = films[~valid_tconst_mask].copy()

print(f"Total films:                  {len(films):,}")
print(f"Films with valid tconst:      {len(films_valid):,}")
print(f"Films without valid tconst:   {len(films_no_tconst):,}")

print(
    "Duplicate VALID tconst values:",
    films_valid["tconst"].duplicated().sum()
)

true_duplicates = films_valid[
    films_valid["tconst"].duplicated(keep=False)
].sort_values("tconst")

if len(true_duplicates) > 0:
    print("\nWARNING: real duplicated IMDb IDs found:")
    print(
        true_duplicates[
            ["film", "tconst", "title", "year"]
        ]
        .head(30)
        .to_string(index=False)
    )
else:
    print("No real duplicated IMDb IDs found.")
# --------------------------------------------------
# Join MovieLens movies with our movie dataset
# --------------------------------------------------
movie_join = links.merge(
    films_valid,
    on="tconst",
    how="inner",
    validate="many_to_one"
)


# --------------------------------------------------
# Coverage statistics
# --------------------------------------------------
n_movielens = len(links)
n_our_films = len(films)
n_matched = len(movie_join)

movielens_coverage = n_matched / n_movielens
our_dataset_coverage = n_matched / n_our_films


print("\n======================================")
print("MOVIELENS ↔ OUR DATASET COVERAGE")
print("======================================")

print(f"MovieLens movies:        {n_movielens:,}")
print(f"Our films:               {n_our_films:,}")
print(f"Matched movies:          {n_matched:,}")

print(
    f"\nMovieLens coverage:      "
    f"{movielens_coverage:.2%}"
)

print(
    f"Our dataset coverage:    "
    f"{our_dataset_coverage:.2%}"
)


# --------------------------------------------------
# Show examples
# --------------------------------------------------
columns_to_show = [
    c for c in
    ["movieId", "tconst", "title", "year", "genres", "votes"]
    if c in movie_join.columns
]

print("\n--- Example matched movies ---")

print(
    movie_join[columns_to_show]
    .head(20)
    .to_string(index=False)
)