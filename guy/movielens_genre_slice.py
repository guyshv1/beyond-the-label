from pathlib import Path
from collections import Counter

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

PROFILE_PATH = (
    OUTPUT_DIR /
    "movielens_profile_likes.parquet"
)

HOLDOUT_PATH = (
    OUTPUT_DIR /
    "movielens_holdout.parquet"
)

TROPE_RESULTS_PATH = (
    OUTPUT_DIR /
    "movielens_trope_results.parquet"
)

BASELINE_RESULTS_PATH = (
    OUTPUT_DIR /
    "movielens_baseline_results.parquet"
)

SLICE_PATH = (
    OUTPUT_DIR /
    "movielens_genre_slices.parquet"
)

COMPARISON_PATH = (
    OUTPUT_DIR /
    "movielens_genre_slice_comparison.csv"
)


# --------------------------------------------------
# Settings
# --------------------------------------------------
TOP_DOMINANT_GENRES = 3


# --------------------------------------------------
# Load data
# --------------------------------------------------
print("Loading data...")

films = pd.read_parquet(FILMS_PATH)
profiles = pd.read_parquet(PROFILE_PATH)
holdout = pd.read_parquet(HOLDOUT_PATH)

trope_results = pd.read_parquet(
    TROPE_RESULTS_PATH
)

baseline_results = pd.read_parquet(
    BASELINE_RESULTS_PATH
)


# --------------------------------------------------
# Exact vector index mapping
# --------------------------------------------------
films = films.copy()

films["vector_index"] = np.arange(
    len(films),
    dtype=np.int32
)


genre_lookup = {
    int(row["vector_index"]):
        parse_genres(row["genres"])

    for _, row in films.iterrows()
}


# --------------------------------------------------
# Use EXACT SAME evaluation users
# --------------------------------------------------
eval_users = (
    trope_results["userId"]
    .astype(int)
    .to_numpy()
)

profiles = profiles[
    profiles["userId"].isin(eval_users)
].copy()

holdout = holdout[
    holdout["userId"].isin(eval_users)
].copy()


profile_groups = {
    int(user_id):
        group["vector_index"]
        .astype(int)
        .to_numpy()

    for user_id, group
    in profiles.groupby("userId")
}


holdout_lookup = (
    holdout
    .set_index("userId")
)


# --------------------------------------------------
# Classify each held-out target
# --------------------------------------------------
print(
    "\nClassifying users into "
    "in-genre / cross-genre..."
)

slice_rows = []


for number, user_id in enumerate(
    eval_users,
    start=1
):
    user_id = int(user_id)

    profile_indices = (
        profile_groups[user_id]
    )

    target_index = int(
        holdout_lookup.loc[
            user_id,
            "vector_index"
        ]
    )


    # --------------------------------------------------
    # Count genres in user's profile
    # --------------------------------------------------
    genre_counts = Counter()

    profile_genre_sets = []

    for vector_index in profile_indices:

        genres = genre_lookup.get(
            int(vector_index),
            set()
        )

        profile_genre_sets.append(genres)

        for genre in genres:
            genre_counts[genre] += 1


    target_genres = genre_lookup.get(
        target_index,
        set()
    )


    # --------------------------------------------------
    # Handle missing genre information
    # --------------------------------------------------
    if (
        not genre_counts
        or not target_genres
    ):
        genre_slice = "Unknown"
        dominant_genres = []

    else:
        dominant_genres = [
            genre
            for genre, count
            in sorted(
                genre_counts.items(),
                key=lambda item: (
                    -item[1],
                    item[0]
                )
            )[
                :TOP_DOMINANT_GENRES
            ]
        ]

        dominant_set = set(
            dominant_genres
        )

        if target_genres & dominant_set:
            genre_slice = "In-genre"
        else:
            genre_slice = "Cross-genre"


    # --------------------------------------------------
    # Descriptive genre similarity
    # --------------------------------------------------
    if target_genres and profile_genre_sets:

        jaccard_scores = [
            jaccard_similarity(
                target_genres,
                profile_genres
            )
            for profile_genres
            in profile_genre_sets
        ]

        mean_genre_similarity = float(
            np.mean(jaccard_scores)
        )

        max_genre_similarity = float(
            np.max(jaccard_scores)
        )

    else:
        mean_genre_similarity = np.nan
        max_genre_similarity = np.nan


    slice_rows.append({
        "userId": user_id,
        "genre_slice": genre_slice,
        "dominant_genres":
            ",".join(dominant_genres),
        "target_genres":
            ",".join(
                sorted(target_genres)
            ),
        "mean_genre_similarity":
            mean_genre_similarity,
        "max_genre_similarity":
            max_genre_similarity
    })


    if number % 1000 == 0:
        print(
            f"Processed "
            f"{number:,}/{len(eval_users):,}"
        )


# --------------------------------------------------
# Slice summary
# --------------------------------------------------
slices = pd.DataFrame(
    slice_rows
)

print("\n======================================")
print("GENRE SLICE COUNTS")
print("======================================")

print(
    slices["genre_slice"]
    .value_counts()
)

print("\nPercentages:")

print(
    (
        slices["genre_slice"]
        .value_counts(normalize=True)
        * 100
    ).round(2)
)


# --------------------------------------------------
# Combine all model results
# --------------------------------------------------
trope_for_merge = (
    trope_results.copy()
)

trope_for_merge["model"] = "Trope"


all_results = pd.concat(
    [
        trope_for_merge,
        baseline_results
    ],
    ignore_index=True,
    sort=False
)


all_results = all_results.merge(
    slices[
        [
            "userId",
            "genre_slice"
        ]
    ],
    on="userId",
    how="left",
    validate="many_to_one"
)


# --------------------------------------------------
# In-genre vs cross-genre comparison
# --------------------------------------------------
rows = []

for genre_slice in [
    "In-genre",
    "Cross-genre"
]:

    for model in [
        "Trope",
        "Genre",
        "Popularity",
        "Random"
    ]:

        df = all_results[
            (
                all_results["genre_slice"]
                == genre_slice
            )
            &
            (
                all_results["model"]
                == model
            )
        ]

        rows.append({
            "genre_slice": genre_slice,
            "model": model,
            "users": len(df),

            "hit_rate_5":
                df["hit@5"].mean(),

            "hit_rate_10":
                df["hit@10"].mean(),

            "hit_rate_20":
                df["hit@20"].mean(),

            "mrr":
                df[
                    "reciprocal_rank"
                ].mean(),

            "ndcg_10":
                df["ndcg@10"].mean(),

            "auc":
                df["auc"].mean(),

            "mean_percentile":
                df[
                    "percentile"
                ].mean(),

            "median_rank":
                df["rank"].median()
        })


comparison = pd.DataFrame(rows)


print("\n======================================")
print("IN-GENRE VS CROSS-GENRE")
print("======================================")

print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# --------------------------------------------------
# Specifically show Trope - Genre delta
# --------------------------------------------------
print("\n======================================")
print("TROPE - GENRE DELTA")
print("======================================")

for genre_slice in [
    "In-genre",
    "Cross-genre"
]:

    subset = comparison[
        comparison["genre_slice"]
        == genre_slice
    ].set_index("model")

    print(f"\n{genre_slice}")

    print(
        "AUC delta:      "
        f"{subset.loc['Trope', 'auc'] - subset.loc['Genre', 'auc']:.4f}"
    )

    print(
        "Hit@10 delta:   "
        f"{subset.loc['Trope', 'hit_rate_10'] - subset.loc['Genre', 'hit_rate_10']:.4f}"
    )

    print(
        "Hit@20 delta:   "
        f"{subset.loc['Trope', 'hit_rate_20'] - subset.loc['Genre', 'hit_rate_20']:.4f}"
    )


# --------------------------------------------------
# Save
# --------------------------------------------------
slices.to_parquet(
    SLICE_PATH,
    index=False
)

comparison.to_csv(
    COMPARISON_PATH,
    index=False
)


print("\n======================================")
print("SAVED")
print("======================================")

print(SLICE_PATH)
print(COMPARISON_PATH)