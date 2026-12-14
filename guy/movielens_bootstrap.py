from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# Paths
# --------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "output"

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

OUTPUT_PATH = (
    OUTPUT_DIR /
    "movielens_bootstrap_results.csv"
)


# --------------------------------------------------
# Settings
# --------------------------------------------------
N_BOOTSTRAP = 5000
RANDOM_SEED = 42


# --------------------------------------------------
# Load data
# --------------------------------------------------
print("Loading results...")

trope = pd.read_parquet(
    TROPE_RESULTS_PATH
)

baselines = pd.read_parquet(
    BASELINE_RESULTS_PATH
)

slices = pd.read_parquet(
    SLICE_PATH
)


# --------------------------------------------------
# Prepare one row per user/model
# --------------------------------------------------
trope = trope.copy()
trope["model"] = "Trope"

all_results = pd.concat(
    [trope, baselines],
    ignore_index=True,
    sort=False
)

all_results = all_results.merge(
    slices[
        ["userId", "genre_slice"]
    ],
    on="userId",
    how="left",
    validate="many_to_one"
)


# --------------------------------------------------
# Paired bootstrap helper
# --------------------------------------------------
def paired_bootstrap(
    model_a,
    model_b,
    metric,
    genre_slice=None
):
    a = all_results[
        all_results["model"] == model_a
    ][
        ["userId", metric, "genre_slice"]
    ].copy()

    b = all_results[
        all_results["model"] == model_b
    ][
        ["userId", metric]
    ].copy()

    if genre_slice is not None:
        a = a[
            a["genre_slice"] == genre_slice
        ]

    merged = a.merge(
        b,
        on="userId",
        suffixes=("_a", "_b"),
        validate="one_to_one"
    )

    differences = (
        merged[f"{metric}_a"].to_numpy()
        -
        merged[f"{metric}_b"].to_numpy()
    )

    observed_delta = float(
        differences.mean()
    )

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    bootstrap_deltas = np.empty(
        N_BOOTSTRAP,
        dtype=np.float64
    )

    n = len(differences)

    for i in range(N_BOOTSTRAP):

        sample_indices = rng.integers(
            0,
            n,
            size=n
        )

        bootstrap_deltas[i] = (
            differences[
                sample_indices
            ].mean()
        )

    lower = float(
        np.percentile(
            bootstrap_deltas,
            2.5
        )
    )

    upper = float(
        np.percentile(
            bootstrap_deltas,
            97.5
        )
    )

    return {
        "slice":
            genre_slice
            if genre_slice is not None
            else "Overall",

        "model_a": model_a,
        "model_b": model_b,
        "metric": metric,
        "users": n,

        "delta":
            observed_delta,

        "ci_lower":
            lower,

        "ci_upper":
            upper,

        "ci_excludes_zero":
            bool(
                lower > 0
                or upper < 0
            )
    }


# --------------------------------------------------
# Run comparisons
# --------------------------------------------------
print(
    f"Running {N_BOOTSTRAP:,} "
    "paired bootstrap samples..."
)

rows = []

metrics = [
    "auc",
    "hit@10",
    "hit@20"
]

genre_slices = [
    None,
    "In-genre",
    "Cross-genre"
]


for genre_slice in genre_slices:

    for metric in metrics:

        # Trope vs Genre
        result = paired_bootstrap(
            "Trope",
            "Genre",
            metric,
            genre_slice
        )

        rows.append(result)

        print(
            result["slice"],
            "| Trope - Genre",
            "|",
            metric,
            "| delta:",
            f"{result['delta']:.4f}",
            "| 95% CI:",
            f"[{result['ci_lower']:.4f}, "
            f"{result['ci_upper']:.4f}]"
        )

        # Trope vs Popularity
        result = paired_bootstrap(
            "Trope",
            "Popularity",
            metric,
            genre_slice
        )

        rows.append(result)

        print(
            result["slice"],
            "| Trope - Popularity",
            "|",
            metric,
            "| delta:",
            f"{result['delta']:.4f}",
            "| 95% CI:",
            f"[{result['ci_lower']:.4f}, "
            f"{result['ci_upper']:.4f}]"
        )


# --------------------------------------------------
# Save
# --------------------------------------------------
results = pd.DataFrame(rows)

results.to_csv(
    OUTPUT_PATH,
    index=False
)


print("\n======================================")
print("BOOTSTRAP SUMMARY")
print("======================================")

print(
    results.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


print("\nSaved to:")
print(OUTPUT_PATH)