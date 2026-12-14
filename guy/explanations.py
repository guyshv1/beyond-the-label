from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

edges_df = pd.read_parquet(DATA / "edges.parquet")
tropes_df = pd.read_parquet(DATA / "tropes.parquet")


# For fast lookup:
# film -> set of all its tropes
film_to_tropes = (
    edges_df.groupby("film")["trope"]
    .agg(set)
    .to_dict()
)

# trope -> metadata
trope_metadata = (
    tropes_df.set_index("trope")[["n_films", "frac_films"]]
    .to_dict("index")
)


def get_shared_tropes(film_a, film_b, top_n=5, min_films=10):
    tropes_a = film_to_tropes.get(film_a, set())
    tropes_b = film_to_tropes.get(film_b, set())

    shared = tropes_a & tropes_b

    # Remove extremely rare tropes that may be too specific
    # to provide a useful explanation.
    shared = [
        trope
        for trope in shared
        if trope_metadata.get(trope, {}).get("n_films", 0) >= min_films
    ]

    # Rarer shared tropes are more informative.
    ranked_shared = sorted(
        shared,
        key=lambda trope: (
            trope_metadata.get(trope, {}).get("frac_films", 1.0),
            trope
        )
    )
    results = []

    for trope in ranked_shared[:top_n]:
        metadata = trope_metadata.get(trope, {})

        results.append({
            "trope": trope,
            "n_films": metadata.get("n_films"),
            "frac_films": metadata.get("frac_films")
        })

    return results


def print_shared_tropes(film_a, film_b, top_n=5):
    shared = get_shared_tropes(
        film_a,
        film_b,
        top_n=top_n
    )

    print(f"\nShared tropes: {film_a} ↔ {film_b}")

    if not shared:
        print("No shared tropes found.")
        return

    for item in shared:
        print(
            f"- {item['trope']} "
            f"(appears in {item['n_films']} films)"
        )