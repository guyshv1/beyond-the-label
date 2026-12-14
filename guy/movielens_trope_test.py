from pathlib import Path

import numpy as np
import pandas as pd

from recommender import get_profile_scores


# --------------------------------------------------
# Paths
# --------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "output"

FILMS_PATH = DATA_DIR / "films.parquet"

PROFILE_PATH = (
    OUTPUT_DIR /
    "movielens_profile_likes.parquet"
)

HOLDOUT_PATH = (
    OUTPUT_DIR /
    "movielens_holdout.parquet"
)

MOVIE_MAP_PATH = (
    OUTPUT_DIR /
    "movielens_movie_map.parquet"
)

ALL_RATINGS_PATH = (
    OUTPUT_DIR /
    "movielens_ratings_matched.parquet"
)


# --------------------------------------------------
# Load data
# --------------------------------------------------
print("Loading evaluation data...")

profiles = pd.read_parquet(PROFILE_PATH)
holdout = pd.read_parquet(HOLDOUT_PATH)
movie_map = pd.read_parquet(MOVIE_MAP_PATH)
all_ratings = pd.read_parquet(ALL_RATINGS_PATH)
films = pd.read_parquet(FILMS_PATH)


# --------------------------------------------------
# Reconstruct exact vector mapping
# --------------------------------------------------
films = films.copy()

films["vector_index"] = np.arange(
    len(films),
    dtype=np.int32
)

films["tconst"] = (
    films["tconst"]
    .astype("string")
    .str.strip()
)

valid_tconst = films["tconst"].str.match(
    r"^tt\d+$",
    na=False
)

vector_lookup = films.loc[
    valid_tconst,
    ["tconst", "vector_index"]
].copy()

print(
    "Duplicate valid tconst:",
    vector_lookup["tconst"].duplicated().sum()
)


# --------------------------------------------------
# MovieLens movieId -> vector index
# --------------------------------------------------
movie_map_with_vectors = movie_map.merge(
    vector_lookup,
    on="tconst",
    how="inner",
    validate="one_to_one"
)

print(
    f"MovieLens movies mapped to vectors: "
    f"{len(movie_map_with_vectors):,}"
)

candidate_indices = (
    movie_map_with_vectors["vector_index"]
    .astype(int)
    .to_numpy()
)

movieid_to_vector = dict(
    zip(
        movie_map_with_vectors["movieId"],
        movie_map_with_vectors["vector_index"]
    )
)

print(f"Candidate movies: {len(candidate_indices):,}")


# --------------------------------------------------
# Test a few users
# --------------------------------------------------
test_users = holdout["userId"].head(5)

print("\n======================================")
print("TROPE USER-PROFILE SMOKE TEST")
print("======================================")

for user_id in test_users:

    user_profile = profiles[
        profiles["userId"] == user_id
    ]

    user_target = holdout[
        holdout["userId"] == user_id
    ].iloc[0]

    profile_indices = (
        user_profile["vector_index"]
        .astype(int)
        .to_numpy()
    )

    target_index = int(
        user_target["vector_index"]
    )

    # --------------------------------------------------
    # Exclude movies the user has already rated.
    # Keep the held-out target, because that is what
    # we are trying to recover.
    # --------------------------------------------------
    user_ratings = all_ratings[
        all_ratings["userId"] == user_id
    ]

    already_rated_indices = {
        int(movieid_to_vector[movie_id])
        for movie_id in user_ratings["movieId"]
        if movie_id in movieid_to_vector
    }

    already_rated_indices.discard(target_index)

    user_candidates = np.array(
        [
            i
            for i in candidate_indices
            if i not in already_rated_indices
        ],
        dtype=int
    )

    scores = get_profile_scores(
        profile_indices,
        user_candidates
    )

    # Sort best to worst
    order = np.argsort(scores)[::-1]

    ranked_indices = user_candidates[order]

    target_positions = np.where(
        ranked_indices == target_index
    )[0]

    print(f"\nUser {user_id}")
    print(f"Profile size:          {len(profile_indices)}")
    print(f"Already rated movies:  {len(already_rated_indices):,}")
    print(f"Candidates:            {len(user_candidates):,}")

    if len(target_positions) == 0:
        print("ERROR: held-out target missing from candidates")
        continue

    rank = int(target_positions[0]) + 1

    target_title = films.iloc[
        target_index
    ]["title"]

    percentile = (
        1 -
        ((rank - 1) / len(user_candidates))
    )

    print(f"Held-out movie:        {target_title}")
    print(f"Held-out rank:         {rank:,}")
    print(f"Percentile:             {percentile:.4f}")