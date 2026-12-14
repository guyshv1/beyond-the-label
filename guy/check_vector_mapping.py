from pathlib import Path
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

FILMS_NPY_PATH = DATA_DIR / "films.npy"
VECTORS_PATH = DATA_DIR / "vectors.npy"
FILMS_PARQUET_PATH = DATA_DIR / "films.parquet"


films_npy = np.load(FILMS_NPY_PATH, allow_pickle=True)
vectors = np.load(VECTORS_PATH)
films_df = pd.read_parquet(FILMS_PARQUET_PATH)


print("======================================")
print("VECTOR MAPPING CHECK")
print("======================================")

print("films.npy shape:      ", films_npy.shape)
print("vectors.npy shape:    ", vectors.shape)
print("films.parquet shape:  ", films_df.shape)

print("\nfilms.npy dtype:")
print(films_npy.dtype)

print("\nFirst 10 entries in films.npy:")
for i in range(min(10, len(films_npy))):
    print(i, repr(films_npy[i]))

print("\nFirst 10 rows of films.parquet:")
print(
    films_df[
        ["film", "tconst", "title", "year"]
    ]
    .head(10)
    .to_string(index=True)
)

print("\nLength check:")
print("len(films.npy) == number of vectors:",
      len(films_npy) == len(vectors))

print("len(films.parquet) == number of vectors:",
      len(films_df) == len(vectors))


# --------------------------------------------------
# Full row-by-row mapping verification
# --------------------------------------------------
parquet_films = films_df["film"].astype(str).to_numpy()
npy_films = films_npy.astype(str)

full_match = np.array_equal(npy_films, parquet_films)

print("\n======================================")
print("FULL MAPPING VERIFICATION")
print("======================================")

print("All films.npy entries match films.parquet row-by-row:",
      full_match)

if not full_match:
    mismatch_indices = np.where(npy_films != parquet_films)[0]

    print("Number of mismatches:", len(mismatch_indices))

    print("\nFirst mismatches:")
    for i in mismatch_indices[:20]:
        print(
            i,
            "films.npy =", repr(npy_films[i]),
            "| films.parquet =", repr(parquet_films[i])
        )