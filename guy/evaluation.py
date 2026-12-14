import numpy as np
import pandas as pd

from recommender import film_names, get_recommendations
from baselines import (
    expected_genre_recall,
    popularity_franchise_recall
)
def evaluate_franchise(franchise_films, k=10):
    recalls = []

    print(f"\nFranchise evaluation (k={k})")
    print("-" * 50)

    for query_film in franchise_films:
        relevant_films = set(franchise_films) - {query_film}

        recommendations = get_recommendations(query_film, k=k)
        recommended_names = [name for name, score in recommendations]

        found = relevant_films.intersection(recommended_names)

        recall = len(found) / len(relevant_films)
        recalls.append(recall)

        print(f"\nQuery: {query_film}")
        print(f"Relevant films found: {len(found)}/{len(relevant_films)}")
        print(f"Recall@{k}: {recall:.3f}")

        for film in relevant_films:
            if film in recommended_names:
                rank = recommended_names.index(film) + 1
                print(f"  {film}: rank {rank}")
            else:
                print(f"  {film}: NOT in top {k}")

    mean_recall = np.mean(recalls)

    print("\n" + "=" * 50)
    print(f"Mean Recall@{k}: {mean_recall:.3f}")

    return mean_recall


def franchise_recall(franchise_films, k):
    recalls = []

    for query_film in franchise_films:
        relevant_films = set(franchise_films) - {query_film}

        recommendations = get_recommendations(query_film, k=k)
        recommended_names = {name for name, score in recommendations}

        found = relevant_films.intersection(recommended_names)

        recall = len(found) / len(relevant_films)
        recalls.append(recall)

    return np.mean(recalls)


def random_franchise_recall(k):
    return k / (len(film_names) - 1)


lotr_films = [
    "TheLordOfTheRingsTheFellowshipOfTheRing",
    "TheLordOfTheRingsTheTwoTowers",
    "TheLordOfTheRingsTheReturnOfTheKing"
]

hobbit_films = [
    "TheHobbitAnUnexpectedJourney",
    "TheHobbitTheDesolationOfSmaug",
    "TheHobbitTheBattleOfTheFiveArmies"
]

star_wars_prequels = [
    "ThePhantomMenace",
    "AttackOfTheClones",
    "RevengeOfTheSith"
]

matrix_films = [
    "TheMatrix1999",
    "TheMatrixReloaded",
    "TheMatrixRevolutions",
    "TheMatrixResurrections"
]

john_wick_films = [
    "JohnWick1",
    "JohnWickChapter2",
    "JohnWickChapter3Parabellum",
    "JohnWickChapter4"
]

back_to_future_films = [
    "BackToTheFuture1985",
    "BackToTheFuturePartII",
    "BackToTheFuturePartIII"
]

harry_potter_films = [
    "HarryPotterAndThePhilosophersStone2001",
    "HarryPotterAndTheChamberOfSecrets2002",
    "HarryPotterAndThePrisonerOfAzkaban2004",
    "HarryPotterAndTheGobletOfFire2005",
    "HarryPotterAndTheOrderOfThePhoenix2007",
    "HarryPotterAndTheHalfBloodPrince2009",
    "HarryPotterAndTheDeathlyHallowsPart1",
    "HarryPotterAndTheDeathlyHallowsPart2"
]


all_franchises = {
    "Lord of the Rings": lotr_films,
    "The Hobbit": hobbit_films,
    "Star Wars Prequels": star_wars_prequels,
    "The Matrix": matrix_films,
    "John Wick": john_wick_films,
    "Back to the Future": back_to_future_films,
    "Harry Potter": harry_potter_films
}


def build_franchise_evaluation():
    rows = []

    for franchise_name, films in all_franchises.items():
        rows.append({
            "Franchise": franchise_name,
            "Number of films": len(films),

            "Recall@5": franchise_recall(films, 5),
            "Recall@10": franchise_recall(films, 10),

            "Genre Recall@5": expected_genre_recall(films, 5),
            "Genre Recall@10": expected_genre_recall(films, 10),

            "Random Recall@5": random_franchise_recall(5),
            "Random Recall@10": random_franchise_recall(10),
            "Popularity Recall@5": popularity_franchise_recall(films, 5),
            "Popularity Recall@10": popularity_franchise_recall(films, 10),
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    evaluation_df = build_franchise_evaluation()
    print(evaluation_df.to_string(index=False))