from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ==================================================
# Paths
# ==================================================
ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_COMPARISON_PATH = (
    OUTPUT_DIR / "movielens_model_comparison.csv"
)

SLICE_COMPARISON_PATH = (
    OUTPUT_DIR / "movielens_genre_slice_comparison.csv"
)

BOOTSTRAP_PATH = (
    OUTPUT_DIR / "movielens_bootstrap_results.csv"
)

TROPE_RESULTS_PATH = (
    OUTPUT_DIR / "movielens_trope_results.parquet"
)

BASELINE_RESULTS_PATH = (
    OUTPUT_DIR / "movielens_baseline_results.parquet"
)

GENRE_SLICES_PATH = (
    OUTPUT_DIR / "movielens_genre_slices.parquet"
)


# ==================================================
# Visual language
# ==================================================
COLORS = {
    "Trope": "#163A5F",        # deep navy
    "Genre": "#C56A1A",        # burnt orange
    "Popularity": "#7A2948",   # burgundy
    "Random": "#7A8694",       # slate
}

BACKGROUND = "#F7F5F2"
GRID = "#D5D7DA"
TEXT = "#20262E"
MUTED = "#65707B"
ACCENT = "#155E63"
CONNECTOR = "#C9CDD2"


plt.rcParams.update({
    "figure.facecolor": BACKGROUND,
    "axes.facecolor": BACKGROUND,
    "axes.edgecolor": TEXT,
    "axes.labelcolor": TEXT,
    "text.color": TEXT,
    "xtick.color": TEXT,
    "ytick.color": TEXT,

    "font.size": 11,
    "axes.titlesize": 17,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,

    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,

    "legend.fontsize": 10.5,

    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ==================================================
# Plot helpers
# ==================================================
def add_header(fig, title, subtitle):
    """
    Add a consistent title/subtitle layout without
    overlapping the plotting area.
    """
    fig.suptitle(
        title,
        x=0.065,
        y=0.985,
        ha="left",
        va="top",
        fontsize=17,
        fontweight="bold",
        color=TEXT
    )

    fig.text(
        0.065,
        0.925,
        subtitle,
        ha="left",
        va="top",
        fontsize=10.5,
        color=MUTED
    )


def save_plot(
    fig,
    filename,
    footnote=None,
    bottom=0.07
):
    """
    Save a publication-style plot while reserving
    space for title/subtitle and an optional footnote.
    """
    if footnote is not None:
        fig.text(
            0.065,
            0.018,
            footnote,
            ha="left",
            va="bottom",
            fontsize=8.9,
            color=MUTED
        )

        bottom = max(bottom, 0.085)

    fig.tight_layout(
        rect=[
            0.04,
            bottom,
            0.985,
            0.885
        ]
    )

    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=350,
        bbox_inches="tight",
        facecolor=BACKGROUND
    )

    plt.close(fig)


# ==================================================
# Load results
# ==================================================
comparison = pd.read_csv(
    MODEL_COMPARISON_PATH
)

slice_comparison = pd.read_csv(
    SLICE_COMPARISON_PATH
)

bootstrap = pd.read_csv(
    BOOTSTRAP_PATH
)

trope = pd.read_parquet(
    TROPE_RESULTS_PATH
)

baselines = pd.read_parquet(
    BASELINE_RESULTS_PATH
)

genre_slices = pd.read_parquet(
    GENRE_SLICES_PATH
)


# ==================================================
# Shared full results table
# ==================================================
trope_full = trope.copy()
trope_full["model"] = "Trope"

all_results = pd.concat(
    [
        trope_full,
        baselines
    ],
    ignore_index=True,
    sort=False
)


# ==================================================
# PLOT 1
# Overall AUC — lollipop plot
# ==================================================
plot_df = comparison[
    comparison["model"].isin(
        [
            "Popularity",
            "Trope",
            "Genre",
            "Random"
        ]
    )
].copy()

model_order = [
    "Popularity",
    "Trope",
    "Genre",
    "Random"
]

plot_df["model"] = pd.Categorical(
    plot_df["model"],
    categories=model_order,
    ordered=True
)

plot_df = plot_df.sort_values(
    "model"
)


fig, ax = plt.subplots(
    figsize=(9.6, 5.8)
)

add_header(
    fig,
    "Overall Held-Out Preference Recovery",
    (
        "MovieLens leave-one-out · 10,000 users · "
        "Forced-choice AUC against unrated candidate movies"
    )
)


y_positions = np.arange(
    len(plot_df)
)


for i, row in enumerate(
    plot_df.itertuples()
):
    value = float(row.auc)
    model = str(row.model)

    ax.hlines(
        y=i,
        xmin=0.5,
        xmax=value,
        color=COLORS[model],
        linewidth=5,
        alpha=0.30,
        zorder=2
    )

    ax.scatter(
        value,
        i,
        s=190,
        color=COLORS[model],
        edgecolor=BACKGROUND,
        linewidth=1.7,
        zorder=3
    )

    ax.text(
        value + 0.012,
        i,
        f"{value:.3f}",
        va="center",
        ha="left",
        fontsize=12,
        fontweight="bold",
        color=COLORS[model]
    )


ax.axvline(
    0.5,
    linestyle="--",
    linewidth=1.4,
    color=COLORS["Random"],
    alpha=0.95,
    zorder=1
)


ax.set_yticks(
    y_positions
)

ax.set_yticklabels(
    plot_df["model"]
)

ax.invert_yaxis()

ax.set_xlim(
    0.47,
    0.975
)

ax.set_xlabel(
    "Forced-choice AUC"
)

ax.set_ylabel("")

ax.grid(
    axis="x",
    color=GRID,
    linewidth=0.8,
    alpha=0.65,
    zorder=0
)


save_plot(
    fig,
    "movielens_v3_overall_auc.png"
)


# ==================================================
# PLOT 2
# Genre-boundary dumbbell
# ==================================================
boundary_df = slice_comparison[
    slice_comparison["model"].isin(
        [
            "Trope",
            "Genre"
        ]
    )
].copy()


slice_order = [
    "In-genre",
    "Cross-genre"
]


# Number of users in each slice
n_by_slice = (
    boundary_df[
        boundary_df["model"] == "Trope"
    ]
    .set_index("genre_slice")["users"]
    .astype(int)
    .to_dict()
)


# Y-axis labels include sample size
slice_labels = [
    (
        f"{slice_name}\n"
        f"(n={n_by_slice[slice_name]:,})"
    )
    for slice_name in slice_order
]


fig, ax = plt.subplots(
    figsize=(10.2, 6.0)
)

add_header(
    fig,
    "Trope vs. Genre AUC Across Preference Types",
    (
        "Cross-genre = held-out movie shares none of the user's "
        "3 most frequent profile genres"
    )
)


for y_pos, slice_name in enumerate(
    slice_order
):
    subset = boundary_df[
        boundary_df["genre_slice"]
        == slice_name
    ].set_index("model")

    trope_auc = float(
        subset.loc[
            "Trope",
            "auc"
        ]
    )

    genre_auc = float(
        subset.loc[
            "Genre",
            "auc"
        ]
    )

    delta = (
        trope_auc
        - genre_auc
    )

    # Connecting line
    ax.hlines(
        y=y_pos,
        xmin=genre_auc,
        xmax=trope_auc,
        linewidth=6,
        color=CONNECTOR,
        zorder=1
    )

    # Genre point
    ax.scatter(
        genre_auc,
        y_pos,
        s=240,
        color=COLORS["Genre"],
        edgecolor=BACKGROUND,
        linewidth=1.8,
        zorder=3
    )

    # Trope point
    ax.scatter(
        trope_auc,
        y_pos,
        s=240,
        color=COLORS["Trope"],
        edgecolor=BACKGROUND,
        linewidth=1.8,
        zorder=3
    )

    # Genre label
    ax.annotate(
        f"Genre\n{genre_auc:.3f}",
        xy=(
            genre_auc,
            y_pos
        ),
        xytext=(
            0,
            -46
        ),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=11,
        fontweight="bold",
        color=COLORS["Genre"]
    )

    # Trope label
    ax.annotate(
        f"Trope\n{trope_auc:.3f}",
        xy=(
            trope_auc,
            y_pos
        ),
        xytext=(
            0,
            -46
        ),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=11,
        fontweight="bold",
        color=COLORS["Trope"]
    )

    # Difference between models
    midpoint = (
        trope_auc
        + genre_auc
    ) / 2

    ax.annotate(
        f"Δ AUC = +{delta:.3f}",
        xy=(
            midpoint,
            y_pos
        ),
        xytext=(
            0,
            21
        ),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="bold",
        color=ACCENT
    )


# Random baseline
ax.axvline(
    0.5,
    linestyle="--",
    linewidth=1.3,
    color=COLORS["Random"],
    zorder=0
)

ax.text(
    0.505,
    0.965,
    "Random = 0.50",
    transform=ax.get_xaxis_transform(),
    ha="left",
    va="top",
    fontsize=9.5,
    color=COLORS["Random"]
)


# Y-axis labels
ax.set_yticks(
    np.arange(
        len(slice_order)
    )
)

ax.set_yticklabels(
    slice_labels,
    fontsize=11,
    fontweight="bold"
)


# Keep In-genre visually above Cross-genre
ax.set_ylim(
    len(slice_order) - 0.42,
    -0.48
)

ax.set_xlim(
    0.15,
    0.90
)

ax.set_xlabel(
    "Forced-choice AUC"
)

ax.set_ylabel("")

ax.grid(
    axis="x",
    color=GRID,
    linewidth=0.8,
    alpha=0.65,
    zorder=0
)


save_plot(
    fig,
    "movielens_v3_genre_boundary_dumbbell.png",
    footnote=(
        "Targeted stress test: because the slice is defined using genre labels, "
        "the cross-genre comparison is not an independent test of the Genre baseline."
    )
)

# ==================================================
# PLOT 3
# Bootstrap forest plot
# ==================================================
forest = bootstrap[
    (
        bootstrap["model_a"]
        == "Trope"
    )
    &
    (
        bootstrap["model_b"]
        == "Genre"
    )
    &
    (
        bootstrap["metric"]
        == "auc"
    )
].copy()


forest_order = [
    "Cross-genre",
    "Overall",
    "In-genre"
]

forest["slice"] = pd.Categorical(
    forest["slice"],
    categories=forest_order,
    ordered=True
)

forest = forest.sort_values(
    "slice"
)


fig, ax = plt.subplots(
    figsize=(10.2, 5.7)
)

add_header(
    fig,
    "Trope–Genre AUC Gap Is Largest in the Cross-Genre Slice",
    (
        "Paired bootstrap over users · "
        "5,000 resamples · 95% confidence intervals"
    )
)


y_positions = np.arange(
    len(forest)
)


for i, row in enumerate(
    forest.itertuples()
):
    left_error = (
        row.delta
        - row.ci_lower
    )

    right_error = (
        row.ci_upper
        - row.delta
    )

    ax.errorbar(
        row.delta,
        i,
        xerr=np.array([
            [left_error],
            [right_error]
        ]),
        fmt="o",
        markersize=10,
        capsize=6,
        capthick=2,
        linewidth=2.2,
        color=ACCENT,
        ecolor=ACCENT,
        zorder=3
    )

    ax.text(
        row.ci_upper + 0.012,
        i,
        (
            f"+{row.delta:.3f}   "
            f"[{row.ci_lower:.3f}, {row.ci_upper:.3f}]"
        ),
        ha="left",
        va="center",
        fontsize=10.5,
        fontweight="bold"
    )


ax.axvline(
    0,
    linestyle="--",
    linewidth=1.3,
    color="#59636E",
    zorder=1
)


forest_labels = [
    (
        f"{row.slice}\n"
        f"(n={int(row.users):,})"
    )
    for row in forest.itertuples()
]


ax.set_yticks(
    y_positions
)

ax.set_yticklabels(
    forest_labels,
    fontsize=11,
    fontweight="bold"
)

ax.invert_yaxis()

ax.set_xlim(
    -0.02,
    0.68
)

ax.set_xlabel(
    "Trope − Genre AUC difference"
)

ax.set_ylabel("")

ax.grid(
    axis="x",
    color=GRID,
    linewidth=0.8,
    alpha=0.65,
    zorder=0
)


save_plot(
    fig,
    "movielens_v3_bootstrap_forest.png"
)


# ==================================================
# PLOT 4
# Full Rank-Recovery / Hit@K curve
# ==================================================
MAX_K = int(
    all_results["candidate_count"].max()
)

k_values = np.unique(
    np.concatenate([
        np.geomspace(
            1,
            MAX_K,
            180
        ).astype(int),

        np.array([
            5,
            10,
            20,
            50,
            100,
            500,
            1000,
            5000,
            10000,
            MAX_K
        ])
    ])
)


def expected_hit_at_k(
    df,
    k
):
    model = df[
        "model"
    ].iloc[0]

    if model == "Random":
        n = df[
            "candidate_count"
        ].to_numpy(
            dtype=float
        )

        return float(
            np.mean(
                np.minimum(
                    k / n,
                    1.0
                )
            )
        )

    tie_count = (
        df[
            "tie_count"
        ]
        .fillna(1)
        .to_numpy(
            dtype=float
        )
    )

    expected_rank = (
        df[
            "rank"
        ]
        .to_numpy(
            dtype=float
        )
    )

    # If a target lies inside a tie block:
    # E[rank] = better_count + (tie_count + 1) / 2
    better_count = (
        expected_rank
        - (
            tie_count + 1
        ) / 2
    )

    probability = (
        k
        - better_count
    ) / tie_count

    probability = np.clip(
        probability,
        0.0,
        1.0
    )

    return float(
        probability.mean()
    )


curve_rows = []


for model in [
    "Trope",
    "Genre",
    "Popularity",
    "Random"
]:
    model_df = all_results[
        all_results["model"]
        == model
    ]

    for k in k_values:
        curve_rows.append({
            "model": model,
            "k": int(k),
            "hit_rate":
                expected_hit_at_k(
                    model_df,
                    k
                )
        })


curve = pd.DataFrame(
    curve_rows
)


fig, ax = plt.subplots(
    figsize=(10.7, 6.3)
)

add_header(
    fig,
    "How Quickly Does Each Model Recover the Hidden Preference?",
    (
        "Full ranking curve across 10,000 held-out user preferences · "
        "x-axis shown on a log scale"
    )
)


for model in [
    "Trope",
    "Genre",
    "Popularity",
    "Random"
]:
    df = curve[
        curve["model"]
        == model
    ]

    linestyle = (
        "--"
        if model == "Random"
        else "-"
    )

    linewidth = (
        1.9
        if model == "Random"
        else 2.9
    )

    ax.plot(
        df["k"],
        df["hit_rate"],
        label=model,
        color=COLORS[model],
        linewidth=linewidth,
        linestyle=linestyle,
    )


for k_ref in [
    10,
    100,
    1000
]:
    ax.axvline(
        k_ref,
        color="#B8BDC4",
        linewidth=0.85,
        linestyle=":",
        zorder=0
    )


ax.set_xscale("log")
ax.set_xlim(
    1,
    MAX_K * 1.20
)

ax.set_ylim(
    0,
    1.025
)

ax.set_xlabel(
    "Recommendation cutoff K (log scale)"
)

ax.set_ylabel(
    "Fraction of held-out movies recovered by K"
)

ax.legend(
    frameon=False,
    ncol=2,
    loc="upper left"
)

ax.grid(
    axis="both",
    color=GRID,
    linewidth=0.7,
    alpha=0.55,
    zorder=0
)


save_plot(
    fig,
    "movielens_v3_rank_recovery_curve.png"
)


# ==================================================
# PLOT 5
# Performance vs. genre distance
# ==================================================
eval_users = set(
    trope["userId"]
)

slice_users = genre_slices[
    genre_slices["userId"]
    .isin(eval_users)
].copy()


# Convert similarity into a more intuitive distance:
# larger x = farther from the user's usual genres
slice_users["genre_distance"] = (
    1.0
    - slice_users[
        "mean_genre_similarity"
    ]
)


# 8 approximately equally sized groups
slice_users["distance_bin"] = pd.qcut(
    slice_users[
        "genre_distance"
    ],
    q=8,
    duplicates="drop"
)


bin_info = (
    slice_users
    .groupby(
        "distance_bin",
        observed=True
    )
    .agg(
        mean_genre_distance=(
            "genre_distance",
            "mean"
        ),
        users=(
            "userId",
            "nunique"
        )
    )
    .reset_index()
)


genre_augmented = (
    all_results
    .merge(
        slice_users[
            [
                "userId",
                "distance_bin",
                "genre_distance"
            ]
        ],
        on="userId",
        how="inner",
        validate="many_to_one"
    )
)


binned = (
    genre_augmented[
        genre_augmented[
            "model"
        ].isin([
            "Trope",
            "Genre",
            "Popularity"
        ])
    ]
    .groupby(
        [
            "model",
            "distance_bin"
        ],
        observed=True
    )
    .agg(
        auc=(
            "auc",
            "mean"
        )
    )
    .reset_index()
    .merge(
        bin_info,
        on="distance_bin",
        how="left"
    )
)


fig, ax = plt.subplots(
    figsize=(10.7, 6.3)
)

add_header(
    fig,
    "Model Performance as Genre Distance Increases",
    (
        "Genre distance = 1 − mean Jaccard similarity to the liked profile · "
        "8 equal-frequency bins (~1,250 users each)"
    )
)


for model in [
    "Trope",
    "Genre",
    "Popularity"
]:
    df = (
        binned[
            binned["model"]
            == model
        ]
        .sort_values(
            "mean_genre_distance"
        )
    )

    ax.plot(
        df[
            "mean_genre_distance"
        ],
        df["auc"],
        marker="o",
        markersize=7.5,
        linewidth=2.8,
        color=COLORS[model],
        label=model
    )


ax.axhline(
    0.5,
    linestyle="--",
    linewidth=1.3,
    color=COLORS["Random"],
    label="Random"
)


ax.set_ylim(
    0.18,
    1.0
)

ax.set_xlabel(
    "Genre distance from user's profile "
    "(1 − mean Jaccard similarity)"
)

ax.set_ylabel(
    "Forced-choice AUC"
)

ax.legend(
    frameon=False,
    ncol=2,
    loc="lower left"
)

ax.grid(
    axis="both",
    color=GRID,
    linewidth=0.7,
    alpha=0.55,
    zorder=0
)


save_plot(
    fig,
    "movielens_v3_genre_distance_curve.png",
    footnote=(
        "Descriptive diagnostic: genre distance is itself defined from genre information, "
        "so the Genre curve is expected to depend strongly on the x-axis."
    )
)


# ==================================================
# PLOT 6
# Trope uplift over Genre as genre distance grows
# ==================================================
trope_user = trope[
    [
        "userId",
        "auc"
    ]
].rename(
    columns={
        "auc": "trope_auc"
    }
)


genre_user = baselines[
    baselines["model"]
    == "Genre"
][
    [
        "userId",
        "auc"
    ]
].rename(
    columns={
        "auc": "genre_auc"
    }
)


uplift = (
    trope_user
    .merge(
        genre_user,
        on="userId",
        validate="one_to_one"
    )
    .merge(
        genre_slices[
            [
                "userId",
                "mean_genre_similarity"
            ]
        ],
        on="userId",
        validate="one_to_one"
    )
)


uplift["genre_distance"] = (
    1.0
    - uplift[
        "mean_genre_similarity"
    ]
)

uplift["auc_delta"] = (
    uplift[
        "trope_auc"
    ]
    - uplift[
        "genre_auc"
    ]
)


uplift["distance_bin"] = pd.qcut(
    uplift[
        "genre_distance"
    ],
    q=8,
    duplicates="drop"
)


rng = np.random.default_rng(
    42
)

N_BOOTSTRAP_UPLIFT = 2000

uplift_rows = []


for _, group in uplift.groupby(
    "distance_bin",
    observed=True
):
    values = group[
        "auc_delta"
    ].to_numpy(
        dtype=float
    )

    observed_delta = float(
        values.mean()
    )

    boot = np.empty(
        N_BOOTSTRAP_UPLIFT,
        dtype=float
    )

    for i in range(
        N_BOOTSTRAP_UPLIFT
    ):
        sample = rng.choice(
            values,
            size=len(values),
            replace=True
        )

        boot[i] = (
            sample.mean()
        )

    uplift_rows.append({
        "genre_distance":
            float(
                group[
                    "genre_distance"
                ].mean()
            ),

        "delta":
            observed_delta,

        "ci_low":
            float(
                np.percentile(
                    boot,
                    2.5
                )
            ),

        "ci_high":
            float(
                np.percentile(
                    boot,
                    97.5
                )
            ),

        "users":
            len(group)
    })


uplift_bins = (
    pd.DataFrame(
        uplift_rows
    )
    .sort_values(
        "genre_distance"
    )
)


x = uplift_bins[
    "genre_distance"
].to_numpy()

y = uplift_bins[
    "delta"
].to_numpy()

low = uplift_bins[
    "ci_low"
].to_numpy()

high = uplift_bins[
    "ci_high"
].to_numpy()


fig, ax = plt.subplots(
    figsize=(10.7, 6.3)
)

add_header(
    fig,
    "Trope–Genre AUC Gap Widens with Genre Distance",
    (
        "Paired user-level AUC difference · "
        "8 equal-frequency bins · "
        "95% bootstrap confidence intervals"
    )
)


ax.fill_between(
    x,
    low,
    high,
    color=ACCENT,
    alpha=0.14,
    linewidth=0
)

ax.plot(
    x,
    y,
    color=ACCENT,
    linewidth=3.1,
    marker="o",
    markersize=8
)


ax.axhline(
    0,
    color="#606A74",
    linestyle="--",
    linewidth=1.3
)


# Label the meaning of the zero line without cluttering the data
ax.annotate(
    "Trope better",
    xy=(
        x.max(),
        0
    ),
    xytext=(
        -6,
        9
    ),
    textcoords="offset points",
    ha="right",
    va="bottom",
    fontsize=9.7,
    color=ACCENT
)

ax.annotate(
    "Genre better",
    xy=(
        x.max(),
        0
    ),
    xytext=(
        -6,
        -11
    ),
    textcoords="offset points",
    ha="right",
    va="top",
    fontsize=9.7,
    color=COLORS["Genre"]
)


ax.set_xlabel(
    "Genre distance from user's profile "
    "(1 − mean Jaccard similarity)"
)

ax.set_ylabel(
    "Trope − Genre forced-choice AUC"
)


# Leave enough room to see the negative bins clearly
y_min = min(
    -0.14,
    float(low.min()) - 0.02
)

y_max = max(
    0.66,
    float(high.max()) + 0.02
)

ax.set_ylim(
    y_min,
    y_max
)


ax.grid(
    axis="both",
    color=GRID,
    linewidth=0.7,
    alpha=0.55,
    zorder=0
)


save_plot(
    fig,
    "movielens_v3_trope_uplift_by_genre_distance.png",
    footnote=(
        "Descriptive diagnostic: genre distance is itself derived from genre information; "
        "the widening gap should therefore be interpreted as where tropes add signal beyond genre similarity, "
        "not as an independent causal comparison."
    )
)


# ==================================================
# Done
# ==================================================
print(
    "\nSaved final publication-style plots:"
)

FINAL_PLOTS = [
    "movielens_v3_overall_auc.png",
    "movielens_v3_genre_boundary_dumbbell.png",
    "movielens_v3_bootstrap_forest.png",
    "movielens_v3_rank_recovery_curve.png",
    "movielens_v3_genre_distance_curve.png",
    "movielens_v3_trope_uplift_by_genre_distance.png",
]

for filename in FINAL_PLOTS:
    print(
        OUTPUT_DIR / filename
    )