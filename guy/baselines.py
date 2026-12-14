from pathlib import Path

import pandas as pd
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

films_df = pd.read_parquet(DATA / "films.parquet")


def parse_genres(genres):
    if pd.isna(genres):
        return set()

    return {
        genre.strip()
        for genre in str(genres).split(",")
        if genre.strip()
    }


def jaccard_similarity(set_a, set_b):
    if not set_a and not set_b:
        return 0.0

    union = set_a | set_b

    if not union:
        return 0.0

    return len(set_a & set_b) / len(union)


def get_genre_recommendations(query_film, k=10):
    query_rows = films_df[films_df["film"] == query_film]

    if query_rows.empty:
        return []

    query_genres = parse_genres(query_rows.iloc[0]["genres"])

    results = []

    for _, row in films_df.iterrows():
        candidate_film = row["film"]

        if candidate_film == query_film:
            continue

        candidate_genres = parse_genres(row["genres"])

        similarity = jaccard_similarity(
            query_genres,
            candidate_genres
        )

        results.append((candidate_film, similarity))

    # Stable sort: highest Jaccard similarity first.
    results.sort(key=lambda x: x[1], reverse=True)

    return results[:k]


film_genres = {
    row["film"]: parse_genres(row["genres"])
    for _, row in films_df.iterrows()
}


def expected_genre_recall(franchise_films, k):
    query_recalls = []

    for query_film in franchise_films:
        query_genres = film_genres[query_film]
        relevant_films = set(franchise_films) - {query_film}

        # Jaccard score of every possible recommendation
        scores = {}

        for candidate_film, candidate_genres in film_genres.items():
            if candidate_film == query_film:
                continue

            scores[candidate_film] = jaccard_similarity(
                query_genres,
                candidate_genres
            )

        relevant_probabilities = []

        for relevant_film in relevant_films:
            relevant_score = scores[relevant_film]

            better_count = sum(
                score > relevant_score
                for score in scores.values()
            )

            tie_count = sum(
                score == relevant_score
                for score in scores.values()
            )

            if better_count >= k:
                probability = 0.0

            elif better_count + tie_count <= k:
                probability = 1.0

            else:
                remaining_slots = k - better_count
                probability = remaining_slots / tie_count

            relevant_probabilities.append(probability)

        query_recall = np.mean(relevant_probabilities)
        query_recalls.append(query_recall)

    return np.mean(query_recalls)



# Popularity baseline: rank films by IMDb number of votes.
popularity_df = films_df[["film", "votes"]].copy()

popularity_df["votes"] = pd.to_numeric(
    popularity_df["votes"],
    errors="coerce"
).fillna(0)

popularity_df = popularity_df.sort_values(
    by=["votes", "film"],
    ascending=[False, True]
)


def get_popularity_recommendations(query_film, k=10):
    candidates = popularity_df[
        popularity_df["film"] != query_film
    ]

    top_k = candidates.head(k)

    return [
        (row["film"], row["votes"])
        for _, row in top_k.iterrows()
    ]


def popularity_franchise_recall(franchise_films, k):
    recalls = []

    for query_film in franchise_films:
        relevant_films = set(franchise_films) - {query_film}

        recommendations = get_popularity_recommendations(
            query_film,
            k=k
        )

        recommended_names = {
            name for name, votes in recommendations
        }

        found = relevant_films.intersection(recommended_names)

        recall = len(found) / len(relevant_films)
        recalls.append(recall)

    return np.mean(recalls)

def get_user_genre_recommendations(
    liked_films,
    k=10
):
    """
    Recommend movies using the same genre-profile
    baseline used in the MovieLens evaluation.

    Candidate score =
    mean Jaccard similarity between the candidate's
    genres and the genres of the movies the user likes.

    IMDb votes are used to break exact score ties.
    Movies already selected by the user are excluded.
    """

    if not liked_films:
        return []

    liked_films = list(
        dict.fromkeys(
            str(film)
            for film in liked_films
        )
    )

    # Keep only films that exist in the dataset
    valid_liked_films = [
        film
        for film in liked_films
        if film in film_genres
    ]

    if not valid_liked_films:
        return []

    profile_genre_sets = [
        film_genres[film]
        for film in valid_liked_films
    ]

    liked_set = set(
        valid_liked_films
    )

    results = []

    for _, row in films_df.iterrows():

        candidate_film = str(
            row["film"]
        )

        if candidate_film in liked_set:
            continue

        candidate_genres = parse_genres(
            row["genres"]
        )

        similarities = [
            jaccard_similarity(
                candidate_genres,
                profile_genres
            )
            for profile_genres
            in profile_genre_sets
        ]

        mean_similarity = float(
            np.mean(similarities)
        )

        votes = pd.to_numeric(
            row["votes"],
            errors="coerce"
        )

        if pd.isna(votes):
            votes = 0

        results.append(
            (
                candidate_film,
                mean_similarity,
                int(votes)
            )
        )

    # Same ranking principle as MovieLens evaluation:
    # 1. Mean genre similarity
    # 2. IMDb popularity as tie-break
    results.sort(
        key=lambda x: (
            x[1],
            x[2]
        ),
        reverse=True
    )

    return results[:k]