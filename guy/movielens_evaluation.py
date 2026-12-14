from pathlib import Path
import time

import numpy as np
import pandas as pd

from recommender import normalized_vectors


# --------------------------------------------------
# Paths
# --------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "output"

FILMS_PATH = DATA_DIR / "films.parquet"

PROFILE_PATH = OUTPUT_DIR / "movielens_profile_likes.parquet"
HOLDOUT_PATH = OUTPUT_DIR / "movielens_holdout.parquet"
MOVIE_MAP_PATH = OUTPUT_DIR / "movielens_movie_map.parquet"
ALL_RATINGS_PATH = OUTPUT_DIR / "movielens_ratings_matched.parquet"

RESULTS_PATH = OUTPUT_DIR / "movielens_trope_results.parquet"
SUMMARY_PATH = OUTPUT_DIR / "movielens_trope_summary.csv"


# --------------------------------------------------
# Evaluation settings
# --------------------------------------------------
EVAL_USERS = 10_000
RANDOM_SEED = 42
BATCH_SIZE = 128


# --------------------------------------------------
# Load data
# --------------------------------------------------
print("Loading MovieLens evaluation data...")

profiles = pd.read_parquet(PROFILE_PATH)
holdout = pd.read_parquet(HOLDOUT_PATH)
movie_map = pd.read_parquet(MOVIE_MAP_PATH)
all_ratings = pd.read_parquet(ALL_RATINGS_PATH)
films = pd.read_parquet(FILMS_PATH)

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


# --------------------------------------------------
# Build MovieLens candidate mapping
# --------------------------------------------------
valid_tconst = films["tconst"].str.match(
    r"^tt\d+$",
    na=False
)

vector_lookup = films.loc[
    valid_tconst,
    ["tconst", "vector_index"]
].copy()

movie_map_vectors = movie_map.merge(
    vector_lookup,
    on="tconst",
    how="inner",
    validate="one_to_one"
)

candidate_indices = (
    movie_map_vectors["vector_index"]
    .astype(int)
    .to_numpy()
)

candidate_vectors = normalized_vectors[
    candidate_indices
]

vector_to_candidate_position = {
    vector_index: position
    for position, vector_index
    in enumerate(candidate_indices)
}

movieid_to_vector = dict(
    zip(
        movie_map_vectors["movieId"],
        movie_map_vectors["vector_index"]
    )
)

print(f"Candidate movies: {len(candidate_indices):,}")


# --------------------------------------------------
# Random evaluation cohort
# --------------------------------------------------
all_users = holdout["userId"].unique()

rng = np.random.default_rng(RANDOM_SEED)

sample_size = min(
    EVAL_USERS,
    len(all_users)
)

eval_users = rng.choice(
    all_users,
    size=sample_size,
    replace=False
)

eval_users = np.sort(eval_users)

print(f"Eligible users total: {len(all_users):,}")
print(f"Evaluation users:     {len(eval_users):,}")


# --------------------------------------------------
# Restrict large tables to evaluation users
# --------------------------------------------------
eval_profiles = profiles[
    profiles["userId"].isin(eval_users)
].copy()

eval_holdout = holdout[
    holdout["userId"].isin(eval_users)
].copy()

eval_ratings = all_ratings[
    all_ratings["userId"].isin(eval_users)
].copy()


profile_groups = {
    user_id: group["vector_index"].astype(int).to_numpy()
    for user_id, group
    in eval_profiles.groupby("userId")
}

rated_groups = {
    user_id: group["movieId"].to_numpy()
    for user_id, group
    in eval_ratings.groupby("userId")
}

holdout_lookup = (
    eval_holdout
    .set_index("userId")
)


# --------------------------------------------------
# Build profile vectors
# --------------------------------------------------
print("\nBuilding user profile vectors...")

profile_matrix = np.zeros(
    (len(eval_users), normalized_vectors.shape[1]),
    dtype=np.float32
)

target_indices = np.zeros(
    len(eval_users),
    dtype=np.int32
)

for i, user_id in enumerate(eval_users):

    profile_indices = profile_groups[user_id]

    profile_matrix[i] = (
        normalized_vectors[profile_indices]
        .mean(axis=0)
    )

    target_indices[i] = int(
        holdout_lookup.loc[
            user_id,
            "vector_index"
        ]
    )


# --------------------------------------------------
# Evaluate in batches
# --------------------------------------------------
print("\nRunning full-catalog trope evaluation...")

start_time = time.time()

results = []

for batch_start in range(
    0,
    len(eval_users),
    BATCH_SIZE
):
    batch_end = min(
        batch_start + BATCH_SIZE,
        len(eval_users)
    )

    batch_profiles = profile_matrix[
        batch_start:batch_end
    ]

    # Mean cosine similarity to profile movies
    scores = (
        batch_profiles
        @ candidate_vectors.T
    )

    for local_i, global_i in enumerate(
        range(batch_start, batch_end)
    ):
        user_id = eval_users[global_i]
        target_index = target_indices[global_i]

        target_position = (
            vector_to_candidate_position[
                target_index
            ]
        )

        # --------------------------------------------------
        # Exclude every movie already rated by this user,
        # except the held-out target.
        # --------------------------------------------------
        rated_movie_ids = rated_groups[user_id]

        for movie_id in rated_movie_ids:
            vector_index = movieid_to_vector.get(
                movie_id
            )

            if (
                vector_index is None
                or vector_index == target_index
            ):
                continue

            candidate_position = (
                vector_to_candidate_position.get(
                    int(vector_index)
                )
            )

            if candidate_position is not None:
                scores[
                    local_i,
                    candidate_position
                ] = -np.inf

        target_score = scores[
            local_i,
            target_position
        ]
        available_mask = np.isfinite(
            scores[local_i]
        )

        available_scores = scores[
            local_i,
            available_mask
        ]

        available_candidates = len(
            available_scores
        )

        better_count = int(
            np.sum(
                available_scores > target_score
            )
        )

        tie_count = int(
            np.sum(
                available_scores == target_score
            )
        )

        rank = better_count + 1

        # Exact forced-choice AUC:
        # probability that the held-out liked movie
        # beats a randomly selected unseen candidate.
        lower_count = (
                available_candidates
                - better_count
                - tie_count
        )

        tied_negative_count = tie_count - 1

        auc = (
                      lower_count
                      + 0.5 * tied_negative_count
              ) / (
                      available_candidates - 1
              )

        percentile = (
            1.0
            - (
                (rank - 1)
                / available_candidates
            )
        )

        results.append({
            "userId": int(user_id),
            "target_vector_index": int(target_index),
            "target_score": float(target_score),
            "rank": rank,
            "candidate_count": available_candidates,
            "percentile": percentile,
            "hit@5": int(rank <= 5),
            "hit@10": int(rank <= 10),
            "hit@20": int(rank <= 20),
            "reciprocal_rank": 1.0 / rank,
            "ndcg@10": (
                1.0 / np.log2(rank + 1)
                if rank <= 10
                else 0.0
            ),
            "tie_count": tie_count,
            "auc": auc,
        })

    print(
        f"Processed "
        f"{batch_end:,}/{len(eval_users):,} users"
    )


# --------------------------------------------------
# Results
# --------------------------------------------------
results_df = pd.DataFrame(results)

elapsed = time.time() - start_time

print("\n======================================")
print("TROPE MODEL — MOVIELENS RESULTS")
print("======================================")

print(f"Users evaluated:       {len(results_df):,}")
print(f"Hit Rate@5:            {results_df['hit@5'].mean():.4f}")
print(f"Hit Rate@10:           {results_df['hit@10'].mean():.4f}")
print(f"Hit Rate@20:           {results_df['hit@20'].mean():.4f}")
print(f"MRR:                   {results_df['reciprocal_rank'].mean():.4f}")
print(f"nDCG@10:               {results_df['ndcg@10'].mean():.4f}")
print(f"Mean percentile:       {results_df['percentile'].mean():.4f}")
print(f"Median rank:           {results_df['rank'].median():,.0f}")
print(f"Mean rank:             {results_df['rank'].mean():,.1f}")
print(f"Runtime:               {elapsed:.1f} seconds")
print(
    f"Forced-choice AUC:     "
    f"{results_df['auc'].mean():.4f}"
)

print(
    f"Targets with ties:      "
    f"{(results_df['tie_count'] > 1).sum():,}"
)

print(
    f"Maximum target tie:     "
    f"{results_df['tie_count'].max():,}"
)


# --------------------------------------------------
# Save detailed results
# --------------------------------------------------
results_df.to_parquet(
    RESULTS_PATH,
    index=False
)

summary = pd.DataFrame([
    {
        "model": "Trope",
        "users": len(results_df),
        "hit_rate_5": results_df["hit@5"].mean(),
        "hit_rate_10": results_df["hit@10"].mean(),
        "hit_rate_20": results_df["hit@20"].mean(),
        "mrr": results_df["reciprocal_rank"].mean(),
        "ndcg_10": results_df["ndcg@10"].mean(),
        "mean_percentile": results_df["percentile"].mean(),
        "median_rank": results_df["rank"].median(),
        "mean_rank": results_df["rank"].mean(),
        "auc": results_df["auc"].mean(),
    }
])

summary.to_csv(
    SUMMARY_PATH,
    index=False
)


print("\n======================================")
print("SAVED")
print("======================================")
print(RESULTS_PATH)
print(SUMMARY_PATH)