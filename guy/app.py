from pathlib import Path
from html import escape
from collections import Counter

import pandas as pd
import streamlit as st
import wordninja

# Show a useful setup message when a fresh clone has no data snapshot yet.
_data_dir = Path(__file__).resolve().parent.parent / "data"
_required = ["films.npy", "vectors.npy", "films.parquet", "edges.parquet", "tropes.parquet"]
_missing = [name for name in _required if not (_data_dir / name).exists()]
if _missing:
    st.set_page_config(page_title="Beyond the Label — Setup", page_icon="🎬", layout="wide")
    st.title("🎬 Beyond the Label")
    st.info("Add an aligned data snapshot to run the local recommender.")
    st.write("Missing files in data/: " + ", ".join(_missing))
    st.markdown("See **docs/DATA.md** and **docs/SETUP.md** for the required inputs and pipeline.")
    st.link_button("Try the live recommender", "https://movie-trope-recommender.streamlit.app/")
    st.stop()

from recommender import (
    get_recommendations,
    get_user_recommendations,
    normalized_vectors,
    film_to_index as vector_film_to_index,
)

from explanations import get_shared_tropes

from baselines import (
    parse_genres,
    jaccard_similarity,
    get_user_genre_recommendations,
)


# ==================================================
# PATHS
# ==================================================

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Movie Trope Recommender",
    page_icon="🎬",
    layout="wide",
)


# ==================================================
# UI STYLING
# ==================================================

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1500px;
        }

        .trope-badge {
            display: inline-block;
            padding: 0.35rem 0.65rem;
            margin: 0.15rem 0.25rem 0.15rem 0;
            border-radius: 999px;
            border: 1px solid rgba(128, 128, 128, 0.35);
            background: rgba(128, 128, 128, 0.10);
            font-size: 0.88rem;
        }

        .section-note {
            opacity: 0.72;
            margin-top: -0.35rem;
            margin-bottom: 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==================================================
# LOAD DATA
# ==================================================

@st.cache_data
def load_films():
    return pd.read_parquet(
        DATA_DIR / "films.parquet"
    ).reset_index(drop=True)


films = load_films()


# Internal film ID -> dataframe row
film_to_row_index = {
    str(film): i
    for i, film in enumerate(
        films["film"]
    )
}


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def pretty_trope_name(trope):
    """
    Convert compact trope IDs into readable labels
    for display only.
    """

    words = wordninja.split(
        str(trope)
    )

    if (
        len(words) >= 2
        and words[-1].lower() == "s"
    ):
        words[-2] = (
            words[-2] + "s"
        )
        words.pop()

    compound_fixes = {
        ("bad", "ass"): "badass",
    }

    fixed_words = []
    i = 0

    while i < len(words):

        if (
            i + 1 < len(words)
            and (
                words[i].lower(),
                words[i + 1].lower()
            )
            in compound_fixes
        ):

            fixed_words.append(
                compound_fixes[
                    (
                        words[i].lower(),
                        words[i + 1].lower()
                    )
                ]
            )

            i += 2

        else:

            fixed_words.append(
                words[i]
            )

            i += 1

    return " ".join(
        fixed_words
    ).title()


def movie_label(index):

    title = films.at[
        index,
        "title"
    ]

    year = films.at[
        index,
        "year"
    ]

    if pd.isna(year):
        return str(title)

    return (
        f"{title} "
        f"({int(year)})"
    )


def display_value(
    value,
    decimals=None
):

    if pd.isna(value):
        return "N/A"

    if decimals is not None:
        return f"{float(value):.{decimals}f}"

    return str(value)


def display_genres(value):

    if pd.isna(value):
        return "N/A"

    return str(value).replace(
        ",",
        ", "
    )


def trope_badges(
    shared_tropes
):

    badges = []

    for item in shared_tropes:

        trope_name = escape(
            pretty_trope_name(
                item["trope"]
            )
        )

        badges.append(
            '<span class="trope-badge">'
            f'{trope_name}'
            '</span>'
        )

    return "".join(
        badges
    )


def get_dominant_genres(
    selected_indices,
    top_n=3
):
    """
    Return the user's most common genres among
    the selected movies.

    Ties are broken alphabetically, matching
    the MovieLens cross-genre evaluation.
    """

    counts = Counter()

    for index in selected_indices:

        genres = parse_genres(
            films.at[
                index,
                "genres"
            ]
        )

        for genre in genres:
            counts[genre] += 1

    sorted_genres = sorted(
        counts.items(),
        key=lambda item: (
            -item[1],
            item[0]
        )
    )

    return [
        genre
        for genre, _
        in sorted_genres[:top_n]
    ]


def get_cross_genre_trope_recommendations(
    liked_films,
    dominant_genres,
    k=10
):
    """
    Return trope-based recommendations that do not
    overlap with the user's top dominant genres.

    This is a demo feature inspired by the
    cross-genre evaluation.
    """

    dominant_set = set(
        dominant_genres
    )

    # Get the full trope ranking first so that
    # filtering still returns the true top-k
    # cross-genre recommendations.
    all_recommendations = (
        get_user_recommendations(
            liked_films,
            k=len(films)
        )
    )

    results = []

    for recommended_film, score in all_recommendations:

        recommended_film = str(
            recommended_film
        )

        recommended_index = (
            film_to_row_index.get(
                recommended_film
            )
        )

        if recommended_index is None:
            continue

        candidate_title = films.at[
            recommended_index,
            "title"
        ]

        candidate_genres = parse_genres(
            films.at[
                recommended_index,
                "genres"
            ]
        )

        # Missing metadata is treated as Unknown,
        # not as cross-genre.
        if (
                pd.isna(candidate_title)
                or not str(candidate_title).strip()
                or not candidate_genres
        ):
            continue

        # Cross-genre = no overlap with the
        # user's top 3 dominant genres.
        if candidate_genres & dominant_set:
            continue

        results.append(
            (
                recommended_film,
                score
            )
        )

        if len(results) >= k:
            break

    return results
def get_closest_profile_film(
    recommended_film,
    liked_films
):
    """
    Find which selected movie has the highest
    trope cosine similarity to a recommendation.
    """

    recommended_film = str(
        recommended_film
    )

    recommended_index = (
        vector_film_to_index.get(
            recommended_film
        )
    )

    if recommended_index is None:
        return None, None

    best_film = None
    best_score = None

    for liked_film in liked_films:

        liked_film = str(
            liked_film
        )

        liked_index = (
            vector_film_to_index.get(
                liked_film
            )
        )

        if liked_index is None:
            continue

        similarity = float(
            normalized_vectors[
                recommended_index
            ]
            @ normalized_vectors[
                liked_index
            ]
        )

        if (
            best_score is None
            or similarity > best_score
        ):
            best_score = similarity
            best_film = liked_film

    return (
        best_film,
        best_score
    )


@st.cache_data
def get_demo_genre_recommendations(
    query_index,
    k=10
):
    """
    Single-film genre baseline used only
    in Similar Movies mode.

    Primary score:
        Jaccard similarity between IMDb genres.

    Tie-break:
        IMDb number of votes.
    """

    query_genres = parse_genres(
        films.at[
            query_index,
            "genres"
        ]
    )

    results = []

    for i, row in films.iterrows():

        if i == query_index:
            continue

        candidate_genres = (
            parse_genres(
                row["genres"]
            )
        )

        similarity = (
            jaccard_similarity(
                query_genres,
                candidate_genres
            )
        )

        if pd.isna(
            row["votes"]
        ):
            votes = 0
        else:
            votes = int(
                row["votes"]
            )

        results.append(
            (
                i,
                similarity,
                votes
            )
        )

    results.sort(
        key=lambda x: (
            x[1],
            x[2]
        ),
        reverse=True
    )

    return results[:k]


# ==================================================
# HEADER
# ==================================================

st.title(
    "🎬 Movie Trope Recommender"
)

st.write(
    "Discover movies based on narrative tropes "
    "rather than only traditional genres."
)

st.caption(
    f"Search across "
    f"{len(films):,} movies."
)

# ==================================================
# HOW IT WORKS
# ==================================================

with st.expander(
    "ℹ️ How does the recommender work?"
):

    st.markdown(
        """
        Each movie is represented by a **trope-based vector**.

        In **Recommend For Me**, your taste profile is built
        from the movies you select. Candidate movies are ranked
        by their **mean cosine similarity** to those movies.

        We evaluated this approach using a **MovieLens
        leave-one-out experiment on 10,000 users**, and compared
        it with Genre and Random baselines.
        
        **AUC** measures how often the held-out liked movie is
        ranked above a randomly chosen unseen candidate movie
        (**0.5 = random, 1.0 = perfect**).

        **Overall AUC:** Tropes **0.853** vs. Genre **0.676**.

        The largest Trope–Genre difference appeared for
        **cross-genre preferences**:
        Tropes **0.845** vs. Genre **0.252** AUC.
        """
    )
# ==================================================
# MODE
# ==================================================

mode = st.radio(
    "Choose a mode:",
    [
        "👤 Recommend For Me",
        "🎬 Similar Movies",
    ],
    horizontal=True,
)


# ==================================================
# NUMBER OF RESULTS
# ==================================================

top_k = st.selectbox(
    "Number of recommendations:",
    options=[
        5,
        10,
        20
    ],
    index=1,
)


# ==================================================
# MODE 1 — RECOMMEND FOR ME
# ==================================================

if mode == "👤 Recommend For Me":

    st.subheader(
        "Choose movies you like"
    )

    selected_indices = (
        st.multiselect(
            "Select at least 3 movies:",
            options=films.index,
            format_func=movie_label,
            placeholder=(
                "Search for movies..."
            ),
        )
    )

    st.caption(
        "Choose at least 3 movies. "
        "For better recommendations, "
        "5 or more is recommended."
    )


    # --------------------------------------------------
    # Not enough movies yet
    # --------------------------------------------------

    if len(selected_indices) < 3:

        st.info(
            "Select at least 3 movies "
            "to build your taste profile."
        )


    # --------------------------------------------------
    # Build recommendations
    # --------------------------------------------------

    else:

        liked_films = [
            str(
                films.at[
                    index,
                    "film"
                ]
            )
            for index
            in selected_indices
        ]


        # ==================================================
        # USER PROFILE SUMMARY
        # ==================================================

        dominant_genres = (
            get_dominant_genres(
                selected_indices,
                top_n=3
            )
        )

        with st.container(
            border=True
        ):

            st.markdown(
                "### Your taste profile"
            )

            profile_summary = (
                f"**{len(selected_indices)} movies selected**"
            )

            if dominant_genres:
                profile_summary += (
                    " · **Top genres:** "
                    + ", ".join(
                        dominant_genres
                    )
                )

            st.markdown(
                profile_summary
            )


        # ==================================================
        # RECOMMENDATION TABS
        # ==================================================

        trope_tab, genre_tab, cross_genre_tab = (
            st.tabs(
                [
                    "🎭 Trope-based recommendations",
                    "🎞️ Genre baseline",
                    "🔀 Cross-genre discovery",
                ]
            )
        )


        # ==================================================
        # USER TROPE RECOMMENDER
        # ==================================================

        with trope_tab:

            st.subheader(
                f"Top {top_k} "
                "trope-based recommendations"
            )

            st.markdown(
                """
                <div class="section-note">
                    Each movie is scored by its mean
                    cosine similarity to the movies
                    you selected.
                </div>
                """,
                unsafe_allow_html=True,
            )

            recommendations = (
                get_user_recommendations(
                    liked_films,
                    k=top_k
                )
            )

            for rank, (
                recommended_film,
                profile_score
            ) in enumerate(
                recommendations,
                start=1
            ):

                recommended_film = str(
                    recommended_film
                )

                recommended_index = (
                    film_to_row_index[
                        recommended_film
                    ]
                )

                recommended_movie = (
                    films.loc[
                        recommended_index
                    ]
                )

                closest_film, closest_score = (
                    get_closest_profile_film(
                        recommended_film,
                        liked_films
                    )
                )

                shared_tropes = []

                if closest_film is not None:

                    shared_tropes = (
                        get_shared_tropes(
                            closest_film,
                            recommended_film,
                            top_n=5
                        )
                    )


                with st.container(
                    border=True
                ):

                    title_col, score_col = (
                        st.columns(
                            [4, 1]
                        )
                    )

                    with title_col:

                        st.markdown(
                            f"### {rank}. "
                            f"{movie_label(recommended_index)}"
                        )

                        st.markdown(
                            "**Genres:** "
                            f"{display_genres(recommended_movie['genres'])}"
                        )

                        st.caption(
                            "IMDb rating: "
                            + display_value(
                                recommended_movie[
                                    "rating"
                                ],
                                decimals=1
                            )
                        )


                    with score_col:

                        st.metric(
                            "Trope profile score",
                            f"{float(profile_score):.3f}"
                        )


                    if closest_film is not None:

                        closest_row = (
                            film_to_row_index[
                                closest_film
                            ]
                        )

                        closest_text = (
                            "**Closest selected movie:** "
                            f"{movie_label(closest_row)}"
                        )

                        if closest_score is not None:
                            closest_text += (
                                " · pairwise similarity "
                                f"{closest_score:.3f}"
                            )

                        st.markdown(
                            closest_text
                        )


                    st.markdown(
                        "**Shared narrative tropes:**"
                    )

                    if shared_tropes:

                        st.markdown(
                            trope_badges(
                                shared_tropes
                            ),
                            unsafe_allow_html=True
                        )

                    else:

                        st.caption(
                            "No sufficiently informative "
                            "shared tropes found."
                        )


        # ==================================================
        # USER GENRE BASELINE
        # ==================================================

        with genre_tab:

            st.subheader(
                f"Top {top_k} "
                "genre-based recommendations"
            )

            st.markdown(
                """
                <div class="section-note">
                    Each movie is scored by its mean
                    Jaccard genre similarity to the
                    movies you selected.
                    IMDb votes break exact score ties.
                </div>
                """,
                unsafe_allow_html=True,
            )

            genre_recommendations = (
                get_user_genre_recommendations(
                    liked_films,
                    k=top_k
                )
            )

            for rank, (
                recommended_film,
                similarity,
                votes
            ) in enumerate(
                genre_recommendations,
                start=1
            ):

                recommended_film = str(
                    recommended_film
                )

                recommended_index = (
                    film_to_row_index[
                        recommended_film
                    ]
                )

                recommended_movie = (
                    films.loc[
                        recommended_index
                    ]
                )


                with st.container(
                    border=True
                ):

                    title_col, score_col = (
                        st.columns(
                            [4, 1]
                        )
                    )

                    with title_col:

                        st.markdown(
                            f"### {rank}. "
                            f"{movie_label(recommended_index)}"
                        )

                        st.markdown(
                            "**Genres:** "
                            f"{display_genres(recommended_movie['genres'])}"
                        )

                        st.caption(
                            "IMDb rating: "
                            + display_value(
                                recommended_movie[
                                    "rating"
                                ],
                                decimals=1
                            )
                        )


                    with score_col:

                        st.metric(
                            "Genre profile score",
                            f"{float(similarity):.3f}"
                        )

                    st.caption(
                        f"IMDb votes: "
                        f"{votes:,}"
                    )
        # ==================================================
        # CROSS-GENRE DISCOVERY
        # ==================================================

        with cross_genre_tab:

            st.subheader(
                f"Top {top_k} "
                "cross-genre discoveries"
            )

            st.markdown(
                """
                <div class="section-note">
                    Trope-based recommendations that avoid
                    your three dominant genres.
                    This feature is inspired by our
                    cross-genre MovieLens analysis.
                </div>
                """,
                unsafe_allow_html=True,
            )

            if dominant_genres:

                st.markdown(
                    "**Genres excluded from this search:** "
                    + ", ".join(
                        dominant_genres
                    )
                )

            cross_genre_recommendations = (
                get_cross_genre_trope_recommendations(
                    liked_films,
                    dominant_genres,
                    k=top_k
                )
            )

            for rank, (
                recommended_film,
                profile_score
            ) in enumerate(
                cross_genre_recommendations,
                start=1
            ):

                recommended_film = str(
                    recommended_film
                )

                recommended_index = (
                    film_to_row_index[
                        recommended_film
                    ]
                )

                recommended_movie = (
                    films.loc[
                        recommended_index
                    ]
                )

                closest_film, closest_score = (
                    get_closest_profile_film(
                        recommended_film,
                        liked_films
                    )
                )

                shared_tropes = []

                if closest_film is not None:

                    shared_tropes = (
                        get_shared_tropes(
                            closest_film,
                            recommended_film,
                            top_n=5
                        )
                    )

                with st.container(
                    border=True
                ):

                    title_col, score_col = (
                        st.columns(
                            [4, 1]
                        )
                    )

                    with title_col:

                        st.markdown(
                            f"### {rank}. "
                            f"{movie_label(recommended_index)}"
                        )

                        st.markdown(
                            "**Genres:** "
                            f"{display_genres(recommended_movie['genres'])}"
                        )

                        st.caption(
                            "IMDb rating: "
                            + display_value(
                                recommended_movie[
                                    "rating"
                                ],
                                decimals=1
                            )
                        )

                    with score_col:

                        st.metric(
                            "Trope profile score",
                            f"{float(profile_score):.3f}"
                        )

                    if closest_film is not None:

                        closest_row = (
                            film_to_row_index[
                                closest_film
                            ]
                        )

                        closest_text = (
                            "**Closest selected movie:** "
                            f"{movie_label(closest_row)}"
                        )

                        if closest_score is not None:
                            closest_text += (
                                " · pairwise similarity "
                                f"{closest_score:.3f}"
                            )

                        st.markdown(
                            closest_text
                        )

                    st.markdown(
                        "**Shared narrative tropes:**"
                    )

                    if shared_tropes:

                        st.markdown(
                            trope_badges(
                                shared_tropes
                            ),
                            unsafe_allow_html=True
                        )

                    else:

                        st.caption(
                            "No sufficiently informative "
                            "shared tropes found."
                        )

# ==================================================
# MODE 2 — SIMILAR MOVIES
# ==================================================

else:

    selected_index = st.selectbox(
        "Search for a movie:",
        options=films.index,
        format_func=movie_label,
        index=None,
        placeholder=(
            "Type a movie title..."
        )
    )


    if selected_index is not None:

        movie = films.loc[
            selected_index
        ]

        query_film = str(
            movie["film"]
        )


        # ==================================================
        # SELECTED MOVIE CARD
        # ==================================================

        with st.container(
            border=True
        ):

            st.subheader(
                movie_label(
                    selected_index
                )
            )

            col1, col2, col3, col4 = (
                st.columns(4)
            )

            col1.metric(
                "IMDb rating",
                display_value(
                    movie["rating"],
                    decimals=1
                )
            )


            if pd.isna(
                movie["votes"]
            ):
                votes_value = "N/A"

            else:
                votes_value = (
                    f"{int(movie['votes']):,}"
                )


            col2.metric(
                "IMDb votes",
                votes_value
            )


            if pd.isna(
                movie["n_tropes"]
            ):
                trope_count = "N/A"

            else:
                trope_count = (
                    f"{int(movie['n_tropes']):,}"
                )


            col3.metric(
                "Tropes",
                trope_count
            )


            if pd.isna(
                movie["year"]
            ):
                year_value = "N/A"

            else:
                year_value = str(
                    int(
                        movie["year"]
                    )
                )


            col4.metric(
                "Year",
                year_value
            )

            st.markdown(
                "**Genres:** "
                f"{display_genres(movie['genres'])}"
            )

            st.caption(
                f"IMDb ID: "
                f"{movie['tconst']}"
            )


        # ==================================================
        # TABS
        # ==================================================

        st.write("")

        trope_tab, genre_tab = (
            st.tabs(
                [
                    "🎭 Similar by Tropes",
                    "🎞️ Similar by Genre"
                ]
            )
        )


        # ==================================================
        # SINGLE MOVIE TROPE
        # ==================================================

        with trope_tab:

            st.subheader(
                f"Top {top_k} "
                "trope-based matches"
            )

            st.markdown(
                """
                <div class="section-note">
                    Ranked by cosine similarity between
                    trope-based movie vectors.
                </div>
                """,
                unsafe_allow_html=True,
            )

            recommendations = (
                get_recommendations(
                    query_film,
                    k=top_k
                )
            )

            for rank, (
                recommended_film,
                similarity
            ) in enumerate(
                recommendations,
                start=1
            ):

                recommended_film = str(
                    recommended_film
                )

                recommended_index = (
                    film_to_row_index[
                        recommended_film
                    ]
                )

                recommended_movie = (
                    films.loc[
                        recommended_index
                    ]
                )

                shared_tropes = (
                    get_shared_tropes(
                        query_film,
                        recommended_film,
                        top_n=5
                    )
                )


                with st.container(
                    border=True
                ):

                    title_col, score_col = (
                        st.columns(
                            [4, 1]
                        )
                    )

                    with title_col:

                        st.markdown(
                            f"### {rank}. "
                            f"{movie_label(recommended_index)}"
                        )

                        st.markdown(
                            "**Genres:** "
                            f"{display_genres(recommended_movie['genres'])}"
                        )

                        st.caption(
                            "IMDb rating: "
                            + display_value(
                                recommended_movie[
                                    "rating"
                                ],
                                decimals=1
                            )
                        )


                    with score_col:

                        st.metric(
                            "Cosine similarity",
                            f"{float(similarity):.3f}"
                        )


                    st.markdown(
                        "**Why is this movie similar?**"
                    )

                    if shared_tropes:

                        st.markdown(
                            trope_badges(
                                shared_tropes
                            ),
                            unsafe_allow_html=True
                        )

                    else:

                        st.caption(
                            "No sufficiently informative "
                            "shared tropes found."
                        )


        # ==================================================
        # SINGLE MOVIE GENRE
        # ==================================================

        with genre_tab:

            st.subheader(
                f"Top {top_k} "
                "genre-based matches"
            )

            st.markdown(
                """
                <div class="section-note">
                    Ranked by Jaccard similarity between
                    IMDb genre sets.
                    IMDb votes break exact ties.
                </div>
                """,
                unsafe_allow_html=True,
            )

            genre_recommendations = (
                get_demo_genre_recommendations(
                    selected_index,
                    k=top_k
                )
            )

            query_genres = (
                parse_genres(
                    movie["genres"]
                )
            )

            for rank, (
                recommended_index,
                similarity,
                votes
            ) in enumerate(
                genre_recommendations,
                start=1
            ):

                recommended_movie = (
                    films.loc[
                        recommended_index
                    ]
                )

                candidate_genres = (
                    parse_genres(
                        recommended_movie[
                            "genres"
                        ]
                    )
                )

                shared_genres = sorted(
                    query_genres
                    & candidate_genres
                )


                with st.container(
                    border=True
                ):

                    title_col, score_col = (
                        st.columns(
                            [4, 1]
                        )
                    )

                    with title_col:

                        st.markdown(
                            f"### {rank}. "
                            f"{movie_label(recommended_index)}"
                        )

                        st.markdown(
                            "**Genres:** "
                            f"{display_genres(recommended_movie['genres'])}"
                        )

                        st.caption(
                            "IMDb rating: "
                            + display_value(
                                recommended_movie[
                                    "rating"
                                ],
                                decimals=1
                            )
                        )


                    with score_col:

                        st.metric(
                            "Genre Jaccard",
                            f"{float(similarity):.3f}"
                        )


                    if shared_genres:

                        st.markdown(
                            "**Shared genres:** "
                            + ", ".join(
                                shared_genres
                            )
                        )

                    else:

                        st.markdown(
                            "**Shared genres:** None"
                        )


                    if (
                        float(similarity) == 1.0
                        and query_genres
                        and candidate_genres
                    ):

                        st.caption(
                            "Exact same IMDb genre set. "
                            "IMDb votes determine the "
                            "order among exact ties."
                        )


                    st.caption(
                        f"IMDb votes: "
                        f"{votes:,}"
                    )
