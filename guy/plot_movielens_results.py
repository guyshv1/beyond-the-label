from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "output"

MODEL_COMPARISON_PATH = (
    OUTPUT_DIR / "movielens_model_comparison.csv"
)

SLICE_COMPARISON_PATH = (
    OUTPUT_DIR / "movielens_genre_slice_comparison.csv"
)

BOOTSTRAP_PATH = (
    OUTPUT_DIR / "movielens_bootstrap_results.csv"
)


model_comparison = pd.read_csv(
    MODEL_COMPARISON_PATH
)

slice_comparison = pd.read_csv(
    SLICE_COMPARISON_PATH
)

bootstrap = pd.read_csv(
    BOOTSTRAP_PATH
)


# ==================================================
# Plot 1: Overall model comparison — AUC
# ==================================================
plot_df = model_comparison.copy()

fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    plot_df["model"],
    plot_df["auc"]
)

ax.axhline(
    0.5,
    linestyle="--",
    linewidth=1,
    label="Random AUC = 0.5"
)

ax.set_title(
    "MovieLens Leave-One-Out Evaluation: AUC"
)

ax.set_xlabel("Model")
ax.set_ylabel("Forced-Choice AUC")
ax.set_ylim(0, 1)

for bar, value in zip(
    bars,
    plot_df["auc"]
):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.015,
        f"{value:.3f}",
        ha="center"
    )

ax.legend()
fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "movielens_auc_comparison.png",
    dpi=300
)

plt.close(fig)


# ==================================================
# Plot 2: Hit Rate comparison
# ==================================================
models = model_comparison["model"]

hit5 = model_comparison["hit_rate_5"]
hit10 = model_comparison["hit_rate_10"]
hit20 = model_comparison["hit_rate_20"]

x = np.arange(len(models))
width = 0.25

fig, ax = plt.subplots(figsize=(9, 5))

ax.bar(
    x - width,
    hit5,
    width,
    label="Hit@5"
)

ax.bar(
    x,
    hit10,
    width,
    label="Hit@10"
)

ax.bar(
    x + width,
    hit20,
    width,
    label="Hit@20"
)

ax.set_title(
    "MovieLens Leave-One-Out: Hit Rate"
)

ax.set_xlabel("Model")
ax.set_ylabel("Hit Rate")

ax.set_xticks(x)
ax.set_xticklabels(models)

ax.legend()

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "movielens_hit_rate_comparison.png",
    dpi=300
)

plt.close(fig)


# ==================================================
# Plot 3: Main result — In vs Cross Genre
# ==================================================
main_df = slice_comparison[
    slice_comparison["model"].isin(
        ["Trope", "Genre"]
    )
].copy()

pivot = main_df.pivot(
    index="genre_slice",
    columns="model",
    values="auc"
)

pivot = pivot.reindex(
    ["In-genre", "Cross-genre"]
)

x = np.arange(len(pivot))
width = 0.35

fig, ax = plt.subplots(figsize=(8, 5))

trope_bars = ax.bar(
    x - width / 2,
    pivot["Trope"],
    width,
    label="Trope"
)

genre_bars = ax.bar(
    x + width / 2,
    pivot["Genre"],
    width,
    label="Genre"
)

ax.axhline(
    0.5,
    linestyle="--",
    linewidth=1,
    label="Random AUC = 0.5"
)

ax.set_title(
    "Trope vs Genre Recommendation Performance"
)

ax.set_xlabel("Held-Out Preference Type")
ax.set_ylabel("Forced-Choice AUC")

ax.set_xticks(x)
ax.set_xticklabels(pivot.index)

ax.set_ylim(0, 1)

for bars in [
    trope_bars,
    genre_bars
]:
    for bar in bars:
        value = bar.get_height()

        ax.text(
            bar.get_x()
            + bar.get_width() / 2,
            value + 0.015,
            f"{value:.3f}",
            ha="center"
        )

ax.legend()

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "movielens_in_vs_cross_genre_auc.png",
    dpi=300
)

plt.close(fig)


# ==================================================
# Plot 4: Bootstrap Trope - Genre AUC delta
# ==================================================
delta_df = bootstrap[
    (bootstrap["model_a"] == "Trope")
    & (bootstrap["model_b"] == "Genre")
    & (bootstrap["metric"] == "auc")
].copy()

order = [
    "Overall",
    "In-genre",
    "Cross-genre"
]

delta_df["slice"] = pd.Categorical(
    delta_df["slice"],
    categories=order,
    ordered=True
)

delta_df = delta_df.sort_values(
    "slice"
)

x = np.arange(len(delta_df))

delta = delta_df["delta"].to_numpy()

lower_error = (
    delta
    - delta_df["ci_lower"].to_numpy()
)

upper_error = (
    delta_df["ci_upper"].to_numpy()
    - delta
)

fig, ax = plt.subplots(figsize=(8, 5))

ax.errorbar(
    x,
    delta,
    yerr=[
        lower_error,
        upper_error
    ],
    fmt="o",
    capsize=5
)

ax.axhline(
    0,
    linestyle="--",
    linewidth=1
)

ax.set_xticks(x)

ax.set_xticklabels(
    delta_df["slice"]
)

ax.set_title(
    "Trope − Genre AUC Difference with 95% Bootstrap CI"
)

ax.set_xlabel("Evaluation Slice")
ax.set_ylabel("AUC Difference")

fig.tight_layout()

fig.savefig(
    OUTPUT_DIR / "movielens_trope_genre_bootstrap_auc.png",
    dpi=300
)

plt.close(fig)


print("Saved plots:")

for filename in [
    "movielens_auc_comparison.png",
    "movielens_hit_rate_comparison.png",
    "movielens_in_vs_cross_genre_auc.png",
    "movielens_trope_genre_bootstrap_auc.png"
]:
    print(
        OUTPUT_DIR / filename
    )