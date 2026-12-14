import numpy as np
from sklearn.neighbors import NearestNeighbors

from recommender import film_names, vectors
from pathlib import Path


import pandas as pd
from sklearn.preprocessing import normalize
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "output"
OUTPUT.mkdir(exist_ok=True)

def compute_nearest_neighbors(k=10):
    # Cosine distance = 1 - cosine similarity
    model = NearestNeighbors(
        n_neighbors=k + 1,
        metric="cosine",
        algorithm="brute",
        n_jobs=-1
    )

    model.fit(vectors)

    distances, indices = model.kneighbors(vectors)

    # First neighbor is always the movie itself
    distances = distances[:, 1:]
    indices = indices[:, 1:]

    similarities = 1 - distances

    return similarities, indices

def summarize_nearest_neighbors(similarities):
    nearest = similarities[:, 0]
    fifth = similarities[:, 4]
    tenth = similarities[:, 9]

    print("\nNearest-Neighbor Structure Summary")
    print("-" * 45)

    print("\n1st nearest neighbor similarity:")
    print(f"Mean:   {np.mean(nearest):.4f}")
    print(f"Median: {np.median(nearest):.4f}")
    print(f"Std:    {np.std(nearest):.4f}")
    print(f"Min:    {np.min(nearest):.4f}")
    print(f"Max:    {np.max(nearest):.4f}")

    print("\n5th nearest neighbor similarity:")
    print(f"Mean:   {np.mean(fifth):.4f}")
    print(f"Median: {np.median(fifth):.4f}")

    print("\n10th nearest neighbor similarity:")
    print(f"Mean:   {np.mean(tenth):.4f}")
    print(f"Median: {np.median(tenth):.4f}")

def compute_pairwise_similarity_distribution(
    mean_10th_neighbor,
    mean_nearest_neighbor,
    block_size=1024,
    bins=100
):
    normalized_vectors = normalize(vectors, norm="l2", axis=1)

    # Keep the full valid cosine-similarity range for the calculation.
    bin_edges = np.linspace(-1.0, 1.0, bins + 1)
    histogram = np.zeros(bins, dtype=np.int64)

    pair_count = 0
    similarity_sum = 0.0
    similarity_squared_sum = 0.0

    min_similarity = np.inf
    max_similarity = -np.inf

    n = len(normalized_vectors)

    # Compute similarities block by block so we do not need to keep
    # the full 19k x 19k similarity matrix in memory.
    for i_start in range(0, n, block_size):
        i_end = min(i_start + block_size, n)
        block_i = normalized_vectors[i_start:i_end]

        print(f"Processing films {i_start} to {i_end - 1}...")

        for j_start in range(i_start, n, block_size):
            j_end = min(j_start + block_size, n)
            block_j = normalized_vectors[j_start:j_end]

            similarities = block_i @ block_j.T

            # In diagonal blocks, keep only the upper triangle:
            # this removes self-similarity and avoids counting pairs twice.
            if i_start == j_start:
                rows, cols = np.triu_indices(
                    similarities.shape[0],
                    k=1
                )
                values = similarities[rows, cols]
            else:
                values = similarities.ravel()

            if values.size == 0:
                continue

            values = np.clip(values, -1.0, 1.0)

            block_histogram, _ = np.histogram(
                values,
                bins=bin_edges
            )
            histogram += block_histogram

            values_64 = values.astype(np.float64, copy=False)

            pair_count += values_64.size
            similarity_sum += values_64.sum()
            similarity_squared_sum += np.dot(
                values_64,
                values_64
            )

            min_similarity = min(
                min_similarity,
                values_64.min()
            )

            max_similarity = max(
                max_similarity,
                values_64.max()
            )

    # Verify that every unique pair was counted exactly once.
    expected_pairs = n * (n - 1) // 2

    print("\nPair count:", pair_count)
    print("Expected pair count:", expected_pairs)

    if pair_count != expected_pairs:
        raise ValueError(
            f"Pair count mismatch: got {pair_count}, "
            f"expected {expected_pairs}"
        )

    # Summary statistics.
    mean_similarity = similarity_sum / pair_count

    variance = (
        similarity_squared_sum / pair_count
        - mean_similarity ** 2
    )

    std_similarity = np.sqrt(max(variance, 0))

    print("\nFull Pairwise Similarity Distribution")
    print("-" * 45)
    print(f"Mean: {mean_similarity:.4f}")
    print(f"Std:  {std_similarity:.4f}")
    print(f"Min:  {min_similarity:.4f}")
    print(f"Max:  {max_similarity:.4f}")

    # Save summary statistics.
    summary_df = pd.DataFrame([{
        "number_of_films": n,
        "number_of_pairs": pair_count,
        "mean_similarity": mean_similarity,
        "std_similarity": std_similarity,
        "min_similarity": min_similarity,
        "max_similarity": max_similarity,
        "mean_10th_neighbor_similarity": mean_10th_neighbor,
        "mean_nearest_neighbor_similarity": mean_nearest_neighbor
    }])

    summary_df.to_csv(
        OUTPUT / "pairwise_similarity_summary.csv",
        index=False
    )

    # Save histogram data.
    bin_centers = (
        bin_edges[:-1] + bin_edges[1:]
    ) / 2

    proportions = histogram / pair_count

    histogram_df = pd.DataFrame({
        "similarity": bin_centers,
        "count": histogram,
        "proportion": proportions,
        "percentage": proportions * 100
    })

    histogram_df.to_csv(
        OUTPUT / "pairwise_similarity_histogram.csv",
        index=False
    )

    return summary_df

if __name__ == "__main__":
    similarities, indices = compute_nearest_neighbors(k=10)
    summarize_nearest_neighbors(similarities)
    print("Nearest-neighbor similarities shape:", similarities.shape)
    print("Nearest-neighbor indices shape:", indices.shape)

    print("\nFirst film:", film_names[0])

    for rank in range(10):
        neighbor_index = indices[0, rank]

        print(
            f"{rank + 1}. "
            f"{film_names[neighbor_index]} - "
            f"similarity: {similarities[0, rank]:.4f}"
        )
    compute_pairwise_similarity_distribution(
        mean_10th_neighbor=float(np.mean(similarities[:, 9])),
        mean_nearest_neighbor=float(np.mean(similarities[:, 0]))
    )