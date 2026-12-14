"""Export the downstream handoff (for Guy's recommender + Itamar's checks).

Reads  ../data/lg_embedding_128d.npz, ../data/films.parquet,
       ../data/lg_communities.parquet, ../data/lg_embedding.parquet,
       ../data/lg_community_names.csv
Writes ../data/vectors.npy, ../data/films.npy      (what recommender.py loads)
       ../handoff/*                                 (the bundle to send)
       ../latent_genre_handoff.zip

The one invariant that matters downstream: row i of films.parquet == row i of
vectors.npy == row i of films.npy. node2vec builds E in films.parquet row order and the
npz stores that film order alongside, so we assert it here and refuse to export on any
mismatch -- this is exactly what check_vector_mapping.py verifies on the other side.
"""

import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
HANDOFF = ROOT / "handoff"

# ---- load + alignment guard ------------------------------------------------------------

films = pd.read_parquet(DATA / "films.parquet")["film"].to_numpy()
z = np.load(DATA / "lg_embedding_128d.npz", allow_pickle=True)
vectors, npz_films = z["vectors"], z["films"]
comm_film = pd.read_parquet(DATA / "lg_communities.parquet")["film"].to_numpy()
emb_film = pd.read_parquet(DATA / "lg_embedding.parquet")["film"].to_numpy()

n = len(films)
assert vectors.shape[0] == n, f"vectors {vectors.shape[0]} != films.parquet {n}"
assert (npz_films == films).all(), "npz film order != films.parquet order"
assert (comm_film == films).all(), "lg_communities.parquet film order != films.parquet order"
assert (emb_film == films).all(), "lg_embedding.parquet film order != films.parquet order"
print(f"alignment OK     : {n:,} films, vectors {vectors.shape}, all files row-aligned")

# ---- write the .npy files recommender.py loads (into data/) ----------------------------

np.save(DATA / "vectors.npy", vectors)
np.save(DATA / "films.npy", films)
print(f"wrote            : {DATA / 'vectors.npy'}  {vectors.shape}")
print(f"wrote            : {DATA / 'films.npy'}    ({n:,},)")

# ---- assemble the handoff bundle -------------------------------------------------------

if HANDOFF.exists():
    shutil.rmtree(HANDOFF)
HANDOFF.mkdir()

bundle = ["vectors.npy", "films.npy", "lg_embedding_128d.npz",
          "lg_embedding.parquet", "lg_communities.parquet", "lg_community_names.csv"]
for f in bundle:
    shutil.copy2(DATA / f, HANDOFF / f)

n_comm = pd.read_parquet(DATA / "lg_communities.parquet")["community"].nunique()
readme = f"""Latent-genre handoff (Yonatan) -- {n:,} films, {n_comm} communities.

For Guy's recommender:
  vectors.npy   ({vectors.shape[0]:,} x {vectors.shape[1]})  128-D node2vec movie embedding, float32
  films.npy     ({n:,},)  film ids, row-aligned to vectors.npy
  -> recommender.py loads DATA/vectors.npy + DATA/films.npy and ranks by cosine similarity.

Also included:
  lg_embedding_128d.npz   self-describing source: members 'vectors' + 'films'
  lg_embedding.parquet    film, title, community, primary_genre, n2v_x, n2v_y (2D map coords)
  lg_communities.parquet  film, title, community
  lg_community_names.csv  community -> name, kind, size

INVARIANT: row i of films.parquet == row i of vectors.npy == row i of films.npy.
Verified by export (asserts) and by check_vector_mapping.py on your side.
"""
(HANDOFF / "README.txt").write_text(readme, encoding="utf-8")
print(f"wrote            : {HANDOFF / 'README.txt'}")

# ---- zip it ----------------------------------------------------------------------------

zip_path = ROOT / "latent_genre_handoff.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in bundle + ["README.txt"]:
        zf.write(HANDOFF / f, f)
print(f"wrote            : {zip_path}  ({zip_path.stat().st_size / 1e6:.1f} MB)")
print(f"\nhandoff ready. bundle: {', '.join(bundle)}")
