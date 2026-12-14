from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# Paths
# --------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "output"

LIKES_PATH = OUTPUT_DIR / "movielens_eligible_likes.parquet"

HOLDOUT_PATH = OUTPUT_DIR / "movielens_holdout.parquet"
PROFILE_LIKES_PATH = OUTPUT_DIR / "movielens_profile_likes.parquet"


# --------------------------------------------------
# Settings
# --------------------------------------------------
RANDOM_SEED = 42


# --------------------------------------------------
# Load eligible likes
# --------------------------------------------------
print("Loading eligible MovieLens likes...")

likes = pd.read_parquet(LIKES_PATH)

print(f"Eligible liked ratings: {len(likes):,}")
print(f"Eligible users:         {likes['userId'].nunique():,}")


# --------------------------------------------------
# Choose one held-out liked movie per user
# --------------------------------------------------
rng = np.random.default_rng(RANDOM_SEED)

holdout_indices = []

for _, group in likes.groupby("userId", sort=False):
    chosen_index = rng.choice(group.index.to_numpy())
    holdout_indices.append(chosen_index)

holdout_indices = np.asarray(holdout_indices)


# --------------------------------------------------
# Split into profile and held-out target
# --------------------------------------------------
holdout = likes.loc[holdout_indices].copy()

profile_likes = likes.drop(index=holdout_indices).copy()


# --------------------------------------------------
# Sanity checks
# --------------------------------------------------
print("\n======================================")
print("LEAVE-ONE-OUT SPLIT")
print("======================================")

print(f"Held-out targets:       {len(holdout):,}")
print(f"Profile liked ratings:  {len(profile_likes):,}")

print(
    "One held-out movie per user:",
    holdout["userId"].nunique() == len(holdout)
)

print(
    "Same users in holdout/profile:",
    set(holdout["userId"]) ==
    set(profile_likes["userId"])
)

profile_counts = (
    profile_likes.groupby("userId")
    .size()
)

print(
    "Minimum profile size:",
    profile_counts.min()
)

print(
    "All profiles have >= 9 movies:",
    (profile_counts >= 9).all()
)


# --------------------------------------------------
# Check that targets are not still in profiles
# --------------------------------------------------
overlap_check = holdout[
    ["userId", "movieId"]
].merge(
    profile_likes[
        ["userId", "movieId"]
    ],
    on=["userId", "movieId"],
    how="inner"
)

print(
    "Held-out target/profile overlaps:",
    len(overlap_check)
)


# --------------------------------------------------
# Example user
# --------------------------------------------------
example_user = holdout["userId"].iloc[0]

example_target = holdout[
    holdout["userId"] == example_user
]

example_profile = profile_likes[
    profile_likes["userId"] == example_user
]


print("\n======================================")
print("EXAMPLE USER")
print("======================================")

print(f"userId: {example_user}")
print(f"Profile size: {len(example_profile)}")

print("\nHeld-out target:")
print(
    example_target[
        ["movieId", "rating", "tconst", "vector_index"]
    ].to_string(index=False)
)

print("\nFirst profile movies:")
print(
    example_profile[
        ["movieId", "rating", "tconst", "vector_index"]
    ]
    .head(10)
    .to_string(index=False)
)


# --------------------------------------------------
# Save
# --------------------------------------------------
holdout.to_parquet(
    HOLDOUT_PATH,
    index=False
)

profile_likes.to_parquet(
    PROFILE_LIKES_PATH,
    index=False
)


print("\n======================================")
print("SAVED")
print("======================================")

print("Holdout targets:")
print(HOLDOUT_PATH)

print("\nProfile likes:")
print(PROFILE_LIKES_PATH)