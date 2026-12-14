from pathlib import Path

from recommender import film_names, vectors, recommend_movies
from evaluation import build_franchise_evaluation


ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "output"
OUTPUT.mkdir(exist_ok=True)


print("Number of films:", len(film_names))
print("Vectors shape:", vectors.shape)


# Demo: recommendations with shared-trope explanations
recommend_movies(
    "TheLordOfTheRingsTheFellowshipOfTheRing",
    k=5,
    explain=True,
    top_tropes=3
)


# Evaluation against baselines
evaluation_df = build_franchise_evaluation()

print("\nFull Franchise Evaluation:")
print(evaluation_df.to_string(index=False))

evaluation_df.to_csv(
    OUTPUT / "franchise_evaluation.csv",
    index=False
)