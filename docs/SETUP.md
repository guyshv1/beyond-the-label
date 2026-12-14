# Beyond the Label

Group 31 final project for **67978: A Needle in a Data Haystack**.

Beyond the Label represents films through TVTropes annotations, learns latent-genre
communities and 128-dimensional movie embeddings, and uses those embeddings in a
trope-based recommender evaluated against genre, popularity, and random baselines.

## Team and responsibilities

- **Itamar Lev Ari** (`itamarleva`) - TVTropes crawl, IMDb matching,
  cleaning, sparse film-by-trope matrix, and bias analysis.
- **Yonatan Zehavi** (`yonatanzehavi`) - latent-genre graph,
  communities, node2vec embeddings, robustness checks, and interactive map.
- **Guy Scheuerman** (`guy1205`) - recommender, MovieLens evaluation,
  baselines, plots, auditing, and Streamlit demo.

## Live demos

- Recommender: https://movie-trope-recommender.streamlit.app
- Latent-genre map: https://latentgenre.netlify.app/

## Archive structure

```text
code/
|-- README.md
|-- requirements.txt
|-- data/README.md
|-- itamar/       # crawl, matching, preprocessing, and bias study
|-- yonatan/      # graph, communities, embeddings, and map
|-- guy/          # recommender, evaluation, plots, and Streamlit app
`-- output/       # generated evaluation tables and plots
```

The submission contains the complete source code. Large raw datasets and generated
model artifacts are not included in the code ZIP. Their required filenames and the
pipeline that creates them are documented below and in `data/README.md`.

## Environment

Python 3.11 is recommended. From the archive's `code/` directory:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

macOS/Linux:

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The pinned NumPy version is required by the latent-genre embedding stack. The combined
requirements file includes both the core pipeline and the optional visualization and
robustness scripts.

## 1. Data pipeline (Itamar)

Run the crawler from `itamar/`:

```bash
cd itamar
python tvtropes_to_send/tvtropes_crawler.py
python build_raw_table.py
python preprocess.py
python bias_study.py
```

Notes:

- Crawling is slow and should respect the delays and resume behavior implemented in the
  crawler.
- `build_raw_table.py` expects the IMDb dataset files in the Kaggle cache path stored in
  its `IMDB` constant. Update that constant if the local Kaggle cache is elsewhere.
- These scripts write to `itamar/data/`. Copy the final aligned files to the top-level
  `data/` directory before running the latent-genre or recommender code.

The central outputs are `films.parquet`, `edges.parquet`, `tropes.parquet`, and
`matrix.npz`. On the final dataset these represent 22,710 films and 26,309 tropes.

## 2. Latent-genre model and embeddings (Yonatan)

Place the aligned data files in top-level `data/`, then run:

```bash
cd yonatan
python run_all.py
python export_handoff.py
```

`run_all.py` builds the graph, projection, communities, resolution analysis, community
names, and 128-dimensional node2vec embedding. `export_handoff.py` validates row order
and produces `data/vectors.npy` and `data/films.npy` for the recommender.

Optional scripts include `compare_leiden.py`, `interactive_genre_map.py`,
`interactive_map.py`, `figure_community_map.py`, and `community_view.py`. More details
are available in `yonatan/README.md`.

## 3. Recommender and Streamlit demo (Guy)

The recommender requires these top-level files:

```text
data/films.npy
data/vectors.npy
data/films.parquet
data/edges.parquet
data/tropes.parquet
```

First verify that the film order and vectors agree:

```bash
python guy/check_vector_mapping.py
```

Run the local demo:

```bash
streamlit run guy/app.py
```

Run the small command-line recommendation and franchise evaluation:

```bash
python guy/main.py
```

The full MovieLens evaluation additionally requires the MovieLens 32M `links.csv` and
`ratings.csv` files in top-level `movieLens/`. The main evaluation order is:

```bash
python guy/movielens_ratings.py
python guy/movielens_profiles.py
python guy/movielens_split.py
python guy/movielens_evaluation.py
python guy/movielens_baseline_evaluation.py
python guy/movielens_genre_slice.py
python guy/movielens_bootstrap.py
python guy/plot_movielens_results_v2.py
```

Evaluation tables and figures are written to top-level `output/`. The scripts use a fixed
seed where sampling is involved so the evaluated user set and bootstrap are reproducible.

## Data alignment

The following alignment is essential:

- row `i` of `films.parquet` identifies matrix row `i`;
- entry `i` of `films.npy` identifies vector row `i`;
- row `i` of `vectors.npy` is the 128-dimensional embedding for that same film.

Both `yonatan/export_handoff.py` and `guy/check_vector_mapping.py` validate this mapping.

