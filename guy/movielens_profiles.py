from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# Paths
# --------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "output"

FILMS_PATH = DATA_DIR / "films.parquet"
VECTORS_PATH = DATA_DIR / "vectors.npy"

MOVIE_MAP_PATH = OUTPUT_DIR / "movielens_movie_map.parquet"
RATINGS_PATH = OUTPUT_DIR / "movielens_ratings_matched.parquet"

LIKES_OUTPUT_PATH = OUTPUT_DIR / "movielens_eligible_likes.parquet"


# --------------------------------------------------
# Settings
# --------------------------------------------------
LIKE_THRESHOLD = 4.0
MIN_LIKED_MOVIES = 10


# --------------------------------------------------
# Load data
# --------------------------------------------------
print("Loading saved MovieLens evaluation data...")

ratings = pd.read_parquet(RATINGS_PATH)
movie_map = pd.read_parquet(MOVIE_MAP_PATH)

films = pd.read_parquet(FILMS_PATH)
vectors = np.load(VECTORS_PATH)


print(f"Ratings loaded:    {len(ratings):,}")
print(f"Movie map loaded:  {len(movie_map):,}")
print(f"Films loaded:      {len(films):,}")
print(f"Vectors shape:     {vectors.shape}")


# --------------------------------------------------
# Reconstruct exact vector index
# --------------------------------------------------
films = films.copy()

films["vector_index"] = np.arange(
    len(films),
    dtype=np.int32
)

vector_lookup = films[
    ["tconst", "vector_index"]
].copy()

vector_lookup["tconst"] = (
    vector_lookup["tconst"]
    .astype("string")
    .str.strip()
)

valid_mask = vector_lookup["tconst"].str.match(
    r"^tt\d+$",
    na=False
)

vector_lookup = vector_lookup[
    valid_mask
].copy()


print("\n======================================")
print("VECTOR LOOKUP")
print("======================================")

print(f"Valid IMDb films with vectors: {len(vector_lookup):,}")
print(
    "Duplicate valid tconst:",
    vector_lookup["tconst"].duplicated().sum()
)


# --------------------------------------------------
# Add vector index to MovieLens movie map
# --------------------------------------------------
movie_map_with_vectors = movie_map.merge(
    vector_lookup,
    on="tconst",
    how="inner",
    validate="one_to_one"
)


print("\n======================================")
print("MOVIELENS -> VECTOR MAPPING")
print("======================================")

print(f"MovieLens matched movies:      {len(movie_map):,}")
print(f"Movies with vector index:      {len(movie_map_with_vectors):,}")

missing_vectors = (
    len(movie_map) -
    len(movie_map_with_vectors)
)

print(f"Missing vectors:               {missing_vectors:,}")


# --------------------------------------------------
# Keep liked ratings only
# --------------------------------------------------
liked = ratings[
    ratings["rating"] >= LIKE_THRESHOLD
].copy()


# --------------------------------------------------
# Keep eligible users
# --------------------------------------------------
liked_counts = (
    liked.groupby("userId")
    .size()
)

eligible_user_ids = liked_counts[
    liked_counts >= MIN_LIKED_MOVIES
].index


eligible_likes = liked[
    liked["userId"].isin(eligible_user_ids)
].copy()


print("\n======================================")
print("ELIGIBLE USERS")
print("======================================")

print(f"Like threshold:                >= {LIKE_THRESHOLD}")
print(f"Minimum liked movies:          {MIN_LIKED_MOVIES}")

print(f"Eligible users:                {len(eligible_user_ids):,}")
print(f"Liked ratings from them:       {len(eligible_likes):,}")


# --------------------------------------------------
# Attach vector index
# --------------------------------------------------
eligible_likes = eligible_likes.merge(
    movie_map_with_vectors[
        ["movieId", "tconst", "vector_index"]
    ],
    on="movieId",
    how="inner",
    validate="many_to_one"
)


print(
    f"Eligible likes with vectors:   "
    f"{len(eligible_likes):,}"
)


# --------------------------------------------------
# Sanity checks
# --------------------------------------------------
print("\n======================================")
print("SANITY CHECKS")
print("======================================")

print(
    "vector_index minimum:",
    eligible_likes["vector_index"].min()
)

print(
    "vector_index maximum:",
    eligible_likes["vector_index"].max()
)

valid_indices = (
    eligible_likes["vector_index"].between(
        0,
        len(vectors) - 1
    )
    .all()
)

print(
    "All vector indices are valid:",
    valid_indices
)


final_counts = (
    eligible_likes.groupby("userId")
    .size()
)

print(
    "All users still have >= 10 liked movies:",
    (final_counts >= MIN_LIKED_MOVIES).all()
)


# --------------------------------------------------
# Example user
# --------------------------------------------------
example_user = eligible_likes["userId"].iloc[0]

example = eligible_likes[
    eligible_likes["userId"] == example_user
]

print("\n======================================")
print("EXAMPLE USER")
print("======================================")

print(f"userId: {example_user}")
print(f"Number of liked movies: {len(example)}")

example_details = example.merge(
    films[
        ["vector_index", "title", "year"]
    ],
    on="vector_index",
    how="left"
)

print(
    example_details[
        [
            "movieId",
            "rating",
            "vector_index",
            "title",
            "year"
        ]
    ]
    .head(20)
    .to_string(index=False)
)


# --------------------------------------------------
# Save
# --------------------------------------------------
eligible_likes.to_parquet(
    LIKES_OUTPUT_PATH,
    index=False
)

print("\n======================================")
print("SAVED")
print("======================================")

print(
    "Eligible MovieLens likes saved to:\n"
    f"{LIKES_OUTPUT_PATH}"
)