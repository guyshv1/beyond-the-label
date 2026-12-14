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
RATINGS_PATH = MOVIELENS_DIR / "ratings.csv"


# --------------------------------------------------
# Load movie mapping
# --------------------------------------------------
print("Loading movie mapping...")

films = pd.read_parquet(FILMS_PATH)

films["tconst"] = films["tconst"].astype("string").str.strip()

valid_tconst_mask = films["tconst"].str.match(
    r"^tt\d+$",
    na=False
)

films_valid = films[valid_tconst_mask].copy()


links = pd.read_csv(
    LINKS_PATH,
    dtype={
        "movieId": "int64",
        "imdbId": "Int64",
        "tmdbId": "Int64"
    }
)

links["tconst"] = links["imdbId"].apply(
    lambda x: f"tt{int(x):07d}" if pd.notna(x) else pd.NA
)


movie_join = links.merge(
    films_valid,
    on="tconst",
    how="inner",
    validate="many_to_one"
)

matched_movie_ids = set(movie_join["movieId"])

print(
    f"Matched movies available for evaluation: "
    f"{len(matched_movie_ids):,}"
)


# --------------------------------------------------
# Read MovieLens ratings in chunks
# --------------------------------------------------
print("\nReading ratings.csv in chunks...")

filtered_chunks = []

total_ratings = 0
matched_ratings = 0

CHUNK_SIZE = 1_000_000

for chunk_number, chunk in enumerate(
    pd.read_csv(
        RATINGS_PATH,
        usecols=["userId", "movieId", "rating"],
        dtype={
            "userId": "int32",
            "movieId": "int32",
            "rating": "float32"
        },
        chunksize=CHUNK_SIZE
    ),
    start=1
):
    total_ratings += len(chunk)

    matched_chunk = chunk[
        chunk["movieId"].isin(matched_movie_ids)
    ].copy()

    matched_ratings += len(matched_chunk)

    filtered_chunks.append(matched_chunk)

    print(
        f"Chunk {chunk_number}: "
        f"{len(chunk):,} ratings read, "
        f"{len(matched_chunk):,} matched"
    )


ratings = pd.concat(
    filtered_chunks,
    ignore_index=True
)


# --------------------------------------------------
# Ratings coverage
# --------------------------------------------------
print("\n======================================")
print("MOVIELENS RATINGS COVERAGE")
print("======================================")

print(f"Total MovieLens ratings:       {total_ratings:,}")
print(f"Ratings on matched movies:     {matched_ratings:,}")

print(
    f"Rating coverage:               "
    f"{matched_ratings / total_ratings:.2%}"
)

print(
    f"\nUsers after movie filtering:   "
    f"{ratings['userId'].nunique():,}"
)

print(
    f"Movies with ratings:           "
    f"{ratings['movieId'].nunique():,}"
)


# --------------------------------------------------
# Define liked movies
# --------------------------------------------------
liked = ratings[
    ratings["rating"] >= 4.0
].copy()

liked_per_user = (
    liked.groupby("userId")
    .size()
)


print("\n======================================")
print("LIKED-MOVIE USER COVERAGE")
print("rating >= 4.0")
print("======================================")

print(f"Liked ratings:                 {len(liked):,}")
print(f"Users with >= 1 liked movie:   {(liked_per_user >= 1).sum():,}")
print(f"Users with >= 5 liked movies:  {(liked_per_user >= 5).sum():,}")
print(f"Users with >= 10 liked movies: {(liked_per_user >= 10).sum():,}")
print(f"Users with >= 20 liked movies: {(liked_per_user >= 20).sum():,}")

print("\nLiked movies per user:")
print(
    liked_per_user.describe(
        percentiles=[0.25, 0.5, 0.75, 0.9, 0.95]
    )
)

# --------------------------------------------------
# Save reusable MovieLens evaluation data
# --------------------------------------------------
OUTPUT_DIR = ROOT / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

RATINGS_MATCHED_PATH = OUTPUT_DIR / "movielens_ratings_matched.parquet"
MOVIE_MAP_PATH = OUTPUT_DIR / "movielens_movie_map.parquet"

ratings.to_parquet(
    RATINGS_MATCHED_PATH,
    index=False
)

movie_join.to_parquet(
    MOVIE_MAP_PATH,
    index=False
)

print("\n======================================")
print("SAVED EVALUATION DATA")
print("======================================")
print("Matched ratings saved to:")
print(RATINGS_MATCHED_PATH)

print("\nMovie mapping saved to:")
print(MOVIE_MAP_PATH)