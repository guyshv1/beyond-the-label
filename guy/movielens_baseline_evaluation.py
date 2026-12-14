from pathlib import Path

import numpy as np
import pandas as pd

from baselines import parse_genres, jaccard_similarity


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
RATINGS_PATH = OUTPUT_DIR / "movielens_ratings_matched.parquet"

TROPE_RESULTS_PATH = OUTPUT_DIR / "movielens_trope_results.parquet"

BASELINE_RESULTS_PATH = (
    OUTPUT_DIR /
    "movielens_baseline_results.parquet"
)

COMPARISON_PATH = (
    OUTPUT_DIR /
    "movielens_model_comparison.csv"
)


# --------------------------------------------------
# Load data
# --------------------------------------------------
print("Loading evaluation data...")

films = pd.read_parquet(FILMS_PATH)
profiles = pd.read_parquet(PROFILE_PATH)
holdout = pd.read_parquet(HOLDOUT_PATH)
movie_map = pd.read_parquet(MOVIE_MAP_PATH)
ratings = pd.read_parquet(RATINGS_PATH)
trope_results = pd.read_parquet(TROPE_RESULTS_PATH)


# --------------------------------------------------
# Reconstruct vector indices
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


movie_map_vectors = movie_map.merge(
    vector_lookup,
    on="tconst",
    how="inner",
    validate="one_to_one"
)


# --------------------------------------------------
# Candidate metadata
# --------------------------------------------------
candidate_df = movie_map_vectors[
    ["movieId", "tconst", "vector_index"]
].merge(
    films[
        [
            "vector_index",
            "film",
            "title",
            "genres",
            "votes"
        ]
    ],
    on="vector_index",
    how="left",
    validate="one_to_one"
).reset_index(drop=True)


candidate_df["votes"] = pd.to_numeric(
    candidate_df["votes"],
    errors="coerce"
).fillna(0)


N_CANDIDATES = len(candidate_df)

print(f"Candidate movies: {N_CANDIDATES:,}")


movieid_to_position = {
    int(movie_id): position
    for position, movie_id
    in enumerate(candidate_df["movieId"])
}

vector_to_position = {
    int(vector_index): position
    for position, vector_index
    in enumerate(candidate_df["vector_index"])
}

candidate_votes = (
    candidate_df["votes"]
    .to_numpy(dtype=np.float64)
)


# --------------------------------------------------
# Genre signatures
# --------------------------------------------------
print("Building genre signatures...")

candidate_genre_sets = [
    frozenset(parse_genres(genres))
    for genres in candidate_df["genres"]
]

signature_to_id = {}
unique_signatures = []
candidate_signature_ids = np.empty(
    N_CANDIDATES,
    dtype=np.int32
)

for position, signature in enumerate(
    candidate_genre_sets
):
    if signature not in signature_to_id:
        signature_to_id[signature] = len(
            unique_signatures
        )
        unique_signatures.append(signature)

    candidate_signature_ids[position] = (
        signature_to_id[signature]
    )


N_SIGNATURES = len(unique_signatures)

print(f"Unique genre signatures: {N_SIGNATURES:,}")


# --------------------------------------------------
# Precompute Jaccard between genre signatures
# --------------------------------------------------
print("Precomputing genre Jaccard matrix...")

genre_jaccard = np.zeros(
    (N_SIGNATURES, N_SIGNATURES),
    dtype=np.float64
)

for i in range(N_SIGNATURES):
    for j in range(i, N_SIGNATURES):
        score = jaccard_similarity(
            unique_signatures[i],
            unique_signatures[j]
        )

        genre_jaccard[i, j] = score
        genre_jaccard[j, i] = score


# --------------------------------------------------
# Use EXACT SAME users as trope evaluation
# --------------------------------------------------
eval_users = (
    trope_results["userId"]
    .astype(int)
    .to_numpy()
)

print(f"Evaluation users: {len(eval_users):,}")


eval_profiles = profiles[
    profiles["userId"].isin(eval_users)
].copy()

eval_holdout = holdout[
    holdout["userId"].isin(eval_users)
].copy()

eval_ratings = ratings[
    ratings["userId"].isin(eval_users)
].copy()


profile_groups = {
    int(user_id):
    group["vector_index"].astype(int).to_numpy()

    for user_id, group
    in eval_profiles.groupby("userId")
}

rated_groups = {
    int(user_id):
    group["movieId"].astype(int).to_numpy()

    for user_id, group
    in eval_ratings.groupby("userId")
}

holdout_lookup = (
    eval_holdout
    .set_index("userId")
)

trope_candidate_counts = (
    trope_results
    .set_index("userId")["candidate_count"]
    .to_dict()
)


# --------------------------------------------------
# Metric helper for tied rankings
# --------------------------------------------------
def metrics_from_tie_block(
    better_count,
    tie_count,
    candidate_count
):
    """
    Expected metrics under random ordering inside
    an exact score tie.
    """

    first_rank = better_count + 1
    last_rank = better_count + tie_count

    tied_ranks = np.arange(
        first_rank,
        last_rank + 1,
        dtype=np.float64
    )

    expected_rank = tied_ranks.mean()

    hit_5 = np.mean(tied_ranks <= 5)
    hit_10 = np.mean(tied_ranks <= 10)
    hit_20 = np.mean(tied_ranks <= 20)

    reciprocal_rank = np.mean(
        1.0 / tied_ranks
    )

    ndcg_values = np.where(
        tied_ranks <= 10,
        1.0 / np.log2(tied_ranks + 1),
        0.0
    )

    ndcg_10 = ndcg_values.mean()

    percentile = (
        1.0
        - (
            (expected_rank - 1)
            / candidate_count
        )
    )

    lower_count = (
        candidate_count
        - better_count
        - tie_count
    )

    auc = (
        lower_count
        + 0.5 * (tie_count - 1)
    ) / (
        candidate_count - 1
    )

    return {
        "rank": expected_rank,
        "candidate_count": candidate_count,
        "percentile": percentile,
        "hit@5": hit_5,
        "hit@10": hit_10,
        "hit@20": hit_20,
        "reciprocal_rank": reciprocal_rank,
        "ndcg@10": ndcg_10,
        "auc": auc,
        "tie_count": tie_count
    }


# --------------------------------------------------
# Random expected metrics
# --------------------------------------------------
max_candidates = max(
    trope_candidate_counts.values()
)

harmonic_numbers = np.cumsum(
    1.0 / np.arange(
        1,
        max_candidates + 1,
        dtype=np.float64
    )
)

random_ndcg_constant = sum(
    1.0 / np.log2(rank + 1)
    for rank in range(1, 11)
)


# --------------------------------------------------
# Evaluate
# --------------------------------------------------
print("\nRunning Genre, Popularity and Random baselines...")

genre_rows = []
popularity_rows = []
random_rows = []


for number, user_id in enumerate(
    eval_users,
    start=1
):
    user_id = int(user_id)

    # --------------------------------------------------
    # Target
    # --------------------------------------------------
    target_vector_index = int(
        holdout_lookup.loc[
            user_id,
            "vector_index"
        ]
    )

    target_position = vector_to_position[
        target_vector_index
    ]


    # --------------------------------------------------
    # Available candidates
    # --------------------------------------------------
    available = np.ones(
        N_CANDIDATES,
        dtype=bool
    )

    for movie_id in rated_groups[user_id]:
        position = movieid_to_position.get(
            int(movie_id)
        )

        if position is not None:
            available[position] = False

    # Held-out target must remain available
    available[target_position] = True

    candidate_count = int(
        available.sum()
    )

    # Ensure identical candidate universe
    assert candidate_count == int(
        trope_candidate_counts[user_id]
    )


    # ==================================================
    # GENRE BASELINE
    # ==================================================
    profile_vector_indices = (
        profile_groups[user_id]
    )

    profile_positions = np.array(
        [
            vector_to_position[int(v)]
            for v in profile_vector_indices
        ],
        dtype=int
    )

    profile_signature_ids = (
        candidate_signature_ids[
            profile_positions
        ]
    )

    unique_profile_ids, counts = np.unique(
        profile_signature_ids,
        return_counts=True
    )

    weights = (
        counts.astype(np.float64)
        / counts.sum()
    )

    # score for each possible genre signature:
    # mean Jaccard similarity to profile movies
    score_by_signature = (
        genre_jaccard[
            :,
            unique_profile_ids
        ]
        @ weights
    )

    genre_scores = score_by_signature[
        candidate_signature_ids
    ]

    target_genre_score = genre_scores[
        target_position
    ]

    target_votes = candidate_votes[
        target_position
    ]

    # Strong genre baseline:
    # primary = genre similarity
    # tie-break = IMDb popularity
    genre_better = (
        available
        & (
            (genre_scores > target_genre_score)
            |
            (
                (genre_scores == target_genre_score)
                &
                (candidate_votes > target_votes)
            )
        )
    )

    genre_tied = (
        available
        & (genre_scores == target_genre_score)
        & (candidate_votes == target_votes)
    )

    genre_metrics = metrics_from_tie_block(
        better_count=int(genre_better.sum()),
        tie_count=int(genre_tied.sum()),
        candidate_count=candidate_count
    )

    genre_rows.append({
        "userId": user_id,
        "model": "Genre",
        "target_score": float(
            target_genre_score
        ),
        **genre_metrics
    })


    # ==================================================
    # POPULARITY BASELINE
    # ==================================================
    popularity_better = (
        available
        & (
            candidate_votes > target_votes
        )
    )

    popularity_tied = (
        available
        & (
            candidate_votes == target_votes
        )
    )

    popularity_metrics = metrics_from_tie_block(
        better_count=int(
            popularity_better.sum()
        ),
        tie_count=int(
            popularity_tied.sum()
        ),
        candidate_count=candidate_count
    )

    popularity_rows.append({
        "userId": user_id,
        "model": "Popularity",
        "target_score": float(
            target_votes
        ),
        **popularity_metrics
    })


    # ==================================================
    # RANDOM BASELINE
    # ==================================================
    n = candidate_count

    expected_rank = (
        n + 1
    ) / 2.0

    random_rows.append({
        "userId": user_id,
        "model": "Random",
        "target_score": np.nan,
        "rank": expected_rank,
        "candidate_count": n,

        "percentile":
            1.0
            - (
                (expected_rank - 1)
                / n
            ),

        "hit@5": min(5 / n, 1.0),
        "hit@10": min(10 / n, 1.0),
        "hit@20": min(20 / n, 1.0),

        "reciprocal_rank":
            harmonic_numbers[n - 1] / n,

        "ndcg@10":
            random_ndcg_constant / n,

        "auc": 0.5,
        "tie_count": np.nan
    })


    if number % 1000 == 0:
        print(
            f"Processed "
            f"{number:,}/{len(eval_users):,} users"
        )


# --------------------------------------------------
# Combine baseline results
# --------------------------------------------------
baseline_results = pd.concat(
    [
        pd.DataFrame(genre_rows),
        pd.DataFrame(popularity_rows),
        pd.DataFrame(random_rows)
    ],
    ignore_index=True
)


baseline_results.to_parquet(
    BASELINE_RESULTS_PATH,
    index=False
)


# --------------------------------------------------
# Summaries
# --------------------------------------------------
def summarize_model(
    df,
    model_name
):
    return {
        "model": model_name,
        "users": len(df),
        "hit_rate_5": df["hit@5"].mean(),
        "hit_rate_10": df["hit@10"].mean(),
        "hit_rate_20": df["hit@20"].mean(),
        "mrr": df["reciprocal_rank"].mean(),
        "ndcg_10": df["ndcg@10"].mean(),
        "auc": df["auc"].mean(),
        "mean_percentile": df["percentile"].mean(),
        "median_rank": df["rank"].median(),
        "mean_rank": df["rank"].mean()
    }


comparison_rows = []


# Trope
comparison_rows.append(
    summarize_model(
        trope_results,
        "Trope"
    )
)


# Baselines
for model_name in [
    "Genre",
    "Popularity",
    "Random"
]:
    model_df = baseline_results[
        baseline_results["model"]
        == model_name
    ]

    comparison_rows.append(
        summarize_model(
            model_df,
            model_name
        )
    )


comparison = pd.DataFrame(
    comparison_rows
)

comparison.to_csv(
    COMPARISON_PATH,
    index=False
)


# --------------------------------------------------
# Print final comparison
# --------------------------------------------------
print("\n======================================")
print("MOVIELENS MODEL COMPARISON")
print("======================================")

print(
    comparison[
        [
            "model",
            "hit_rate_5",
            "hit_rate_10",
            "hit_rate_20",
            "mrr",
            "ndcg_10",
            "auc",
            "mean_percentile",
            "median_rank"
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


print("\n======================================")
print("SAVED")
print("======================================")

print(BASELINE_RESULTS_PATH)
print(COMPARISON_PATH)