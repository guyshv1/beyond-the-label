from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "output"


def plot_pairwise_similarity_distribution():

    # ---------------------------------------------------------
    # Load previously computed results
    # ---------------------------------------------------------
    histogram_df = pd.read_csv(
        OUTPUT / "pairwise_similarity_histogram.csv"
    )

    summary_df = pd.read_csv(
        OUTPUT / "pairwise_similarity_summary.csv"
    )

    summary = summary_df.iloc[0]

    n_films = int(summary["number_of_films"])
    n_pairs = int(summary["number_of_pairs"])

    mean_similarity = summary["mean_similarity"]
    min_similarity = summary["min_similarity"]
    max_similarity = summary["max_similarity"]

    mean_10th_neighbor = summary[
        "mean_10th_neighbor_similarity"
    ]

    mean_nearest_neighbor = summary[
        "mean_nearest_neighbor_similarity"
    ]

    bin_centers = histogram_df["similarity"].to_numpy()
    proportions = histogram_df["proportion"].to_numpy()

    # Width of each histogram bin
    bin_width = bin_centers[1] - bin_centers[0]

    # ---------------------------------------------------------
    # Plot
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5.5))

    # Pairwise similarity distribution
    ax.bar(
        bin_centers,
        proportions,
        width=bin_width,
        color="#4C78A8",
        edgecolor="white",
        linewidth=0.3
    )

    # Mean similarity across all unique film pairs
    ax.axvline(
        mean_similarity,
        color="#E45756",
        linestyle="--",
        linewidth=2.0,
        label=(
            f"Mean similarity of all film pairs "
            f"= {mean_similarity:.3f}"
        )
    )

    # Mean similarity of each film's 10th-nearest neighbor
    ax.axvline(
        mean_10th_neighbor,
        color="#F2A541",
        linestyle=":",
        linewidth=2.5,
        label=(
            f"Average 10th-nearest neighbor "
            f"= {mean_10th_neighbor:.3f}"
        )
    )

    # Mean similarity of each film's nearest neighbor
    ax.axvline(
        mean_nearest_neighbor,
        color="#54A24B",
        linestyle="-.",
        linewidth=2.5,
        label=(
            f"Average nearest neighbor "
            f"= {mean_nearest_neighbor:.3f}"
        )
    )

    # ---------------------------------------------------------
    # Axes
    # ---------------------------------------------------------

    # Show the complete range actually observed in the data,
    # with a small amount of padding.
    x_padding = 0.03

    ax.set_xlim(
        max(-1.0, min_similarity - x_padding),
        min(1.0, max_similarity + x_padding)
    )

    # Show proportions as percentages.
    ax.yaxis.set_major_formatter(
        PercentFormatter(xmax=1.0)
    )

    ax.set_xlabel("Cosine similarity")

    ax.set_ylabel(
        f"Share of film pairs in each "
        f"{bin_width:.2f} similarity bin"
    )

    # ---------------------------------------------------------
    # Titles
    # ---------------------------------------------------------
    fig.suptitle(
        "Cosine Similarity of All Film Pairs "
        "and Their Nearest Neighbors",
        fontsize=15
    )

    ax.set_title(
        f"{n_films:,} films · {n_pairs:,} unique film pairs",
        fontsize=10
    )

    # ---------------------------------------------------------
    # Legend
    # ---------------------------------------------------------
    ax.legend(
        loc="upper right"
    )

    # ---------------------------------------------------------
    # Save
    # ---------------------------------------------------------
    fig.tight_layout()

    output_path = (
        OUTPUT / "pairwise_similarity_distribution.png"
    )

    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved plot:", output_path)


if __name__ == "__main__":
    plot_pairwise_similarity_distribution()