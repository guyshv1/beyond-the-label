from pathlib import Path

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from explanations import get_shared_tropes


# ==================================================
# PATHS
# ==================================================

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


# ==================================================
# LOAD MOVIE VECTORS
# ==================================================

film_names = np.load(
    DATA / "films.npy",
    allow_pickle=True
)

vectors = np.load(
    DATA / "vectors.npy"
)


# Film name -> vector index
film_to_index = {
    str(name): i
    for i, name in enumerate(film_names)
}


# ==================================================
# NORMALIZED VECTORS
# ==================================================

vector_norms = np.linalg.norm(
    vectors,
    axis=1,
    keepdims=True
)

normalized_vectors = np.divide(
    vectors,
    vector_norms,
    out=np.zeros_like(
        vectors,
        dtype=float
    ),
    where=vector_norms != 0
)


# ==================================================
# SINGLE-MOVIE RECOMMENDATION
# ==================================================

def get_recommendations(
    query_film,
    k=10
):
    """
    Return the top-k movies most similar to one
    query movie using cosine similarity between
    trope-based movie vectors.
    """

    query_film = str(query_film)

    query_index = film_to_index.get(
        query_film
    )

    if query_index is None:
        return []

    query_vector = vectors[
        query_index
    ].reshape(1, -1)

    similarities = cosine_similarity(
        query_vector,
        vectors
    )[0]

    ranked_indices = (
        similarities
        .argsort()[::-1]
    )

    results = []

    for i in ranked_indices:

        if i == query_index:
            continue

        results.append(
            (
                str(film_names[i]),
                float(similarities[i])
            )
        )

        if len(results) >= k:
            break

    return results


# ==================================================
# USER PROFILE
# ==================================================

def build_user_profile(
    vector_indices
):
    """
    Build a user preference profile from the
    trope vectors of movies the user likes.

    Each movie vector is normalized first.
    The user profile is their mean vector.
    """

    vector_indices = np.asarray(
        vector_indices,
        dtype=int
    )

    if len(vector_indices) == 0:
        return None

    return normalized_vectors[
        vector_indices
    ].mean(axis=0)


def get_profile_scores(
    profile_vector_indices,
    candidate_vector_indices
):
    """
    Score candidate movies by their mean cosine
    similarity to the movies in the user's profile.

    This is the same scoring method used in the
    MovieLens evaluation.
    """

    profile = build_user_profile(
        profile_vector_indices
    )

    if profile is None:
        return np.array([])

    candidate_vector_indices = np.asarray(
        candidate_vector_indices,
        dtype=int
    )

    return (
        normalized_vectors[
            candidate_vector_indices
        ]
        @ profile
    )


# ==================================================
# USER RECOMMENDATION
# ==================================================

def get_user_recommendations(
    liked_films,
    k=10
):
    """
    Recommend movies for a user based on multiple
    movies they like.

    Candidate score =
    mean cosine similarity to the liked movies.

    Movies already selected by the user are excluded
    from the recommendations.
    """

    if not liked_films:
        return []

    # Remove duplicates while keeping order
    liked_films = list(
        dict.fromkeys(
            str(film)
            for film in liked_films
        )
    )

    # Keep only films that exist in our vector data
    profile_indices = [
        film_to_index[film]
        for film in liked_films
        if film in film_to_index
    ]

    if not profile_indices:
        return []

    profile_index_set = set(
        profile_indices
    )

    # All movies except those already selected
    candidate_indices = np.array(
        [
            i
            for i in range(len(film_names))
            if i not in profile_index_set
        ],
        dtype=int
    )

    scores = get_profile_scores(
        profile_indices,
        candidate_indices
    )

    ranked_positions = (
        scores
        .argsort()[::-1]
    )

    results = []

    for position in ranked_positions[:k]:

        vector_index = int(
            candidate_indices[position]
        )

        results.append(
            (
                str(
                    film_names[
                        vector_index
                    ]
                ),
                float(
                    scores[position]
                )
            )
        )

    return results


# ==================================================
# CONSOLE DEMO
# ==================================================

def recommend_movies(
    query_film,
    k=5,
    explain=True,
    top_tropes=5
):
    recommendations = (
        get_recommendations(
            query_film,
            k
        )
    )

    if not recommendations:
        print(
            f"Film '{query_film}' not found."
        )
        return

    print(
        f"\nTop {k} recommendations "
        f"for {query_film}:\n"
    )

    for rank, (
        film,
        similarity
    ) in enumerate(
        recommendations,
        start=1
    ):

        print(
            f"{rank}. {film} "
            f"- similarity: "
            f"{similarity:.4f}"
        )

        if explain:

            shared_tropes = (
                get_shared_tropes(
                    query_film,
                    film,
                    top_n=top_tropes
                )
            )

            if shared_tropes:

                trope_names = [
                    item["trope"]
                    for item in shared_tropes
                ]

                print(
                    "   Shared tropes: "
                    + ", ".join(
                        trope_names
                    )
                )

        print()


# ==================================================
# SEARCH HELPER
# ==================================================

def find_films(
    search_text,
    limit=20
):
    search_text = str(
        search_text
    ).lower()

    matches = [
        str(name)
        for name in film_names
        if search_text
        in str(name).lower()
    ]

    print(
        f"\nFilms containing "
        f"'{search_text}':"
    )

    for name in matches[:limit]:
        print(name)

    print(
        f"\nFound "
        f"{len(matches)} matches."
    )

    return matches