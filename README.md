# Beyond the Label

### Discover films through the stories they tell

A complete data science project that turns narrative tropes into a film network,
discovers latent communities, learns movie embeddings, and serves explainable recommendations.

**[Try the recommender](https://movie-trope-recommender.streamlit.app/)** ·
**[Explore the interactive map](https://latentgenre.netlify.app/)** ·
**[Read the final report](docs/final-report.pdf)** ·
**[Setup and pipeline](docs/SETUP.md)**

![Live movie recommender showing The Matrix](docs/assets/movie-demo.jpg)

## At a glance

| Data / experiment | Final submitted snapshot |
|---|---:|
| Films | 22,710 |
| Narrative tropes | 26,309 |
| Film–trope relationships | 1,227,114 |
| Movie embedding dimensions | 128 |
| MovieLens evaluation users | 10,000 |
| Shared candidate universe | 17,512 movies |

Created for **67978 — A Needle in a Data Haystack**, The Hebrew University of Jerusalem.
This repository presents the **whole team project**, from data collection to the user interface.

## The question

Two films can share a genre without sharing a story. Can recurring narrative devices
such as *Chosen One*, *Bittersweet Ending*, and *Unreliable Narrator* reveal more useful
relationships than broad genre labels?

We investigate two connected problems:

- **Discovering latent genres:** do trope-based film communities reveal structure that crosses IMDb genres?
- **Recommendation:** can these representations recover held-out preferences and explain why films match?

## The complete pipeline

1. **Collect and clean:** crawl TVTropes film and animation pages; match IMDb metadata;
   resolve duplicates, ambiguous titles and non-film entries; construct a sparse film–trope matrix.
2. **Model the network:** build a bipartite graph; apply TF-IDF weighting and a cosine
   k-nearest-neighbor projection to prevent ubiquitous tropes from dominating similarity.
3. **Discover structure:** detect Louvain communities, study resolution and compare with
   Leiden; characterize communities with distinctive tropes and genre distributions.
4. **Learn representations:** train 128-dimensional node2vec embeddings on the film graph;
   use UMAP and interactive visualizations to explore their structure.
5. **Recommend and explain:** rank films by embedding cosine similarity; average normalized
   vectors to create a personal taste profile; explain matches with shared narrative tropes.
6. **Evaluate:** compare against Genre, Popularity and Random on identical MovieLens users
   and candidates; examine cross-genre behavior and paired-bootstrap uncertainty.

## Interactive interfaces

### Movie recommender — Streamlit

- **Similar Movies:** select one film and inspect its nearest neighbors, cosine scores,
  IMDb metadata and shared-trope explanations.
- **Recommend For Me:** choose at least three films to build a taste profile.
- **Genre baseline:** compare recommendations with a conventional genre-based method.
- **Cross-Genre Discovery:** explore recommendations outside the profile's dominant genres.

The deployed app was checked on **14 December 2026**: it loaded 22,710 films and returned
recommendations for *The Matrix (1999)*. Streamlit Community Cloud may sleep after inactivity;
use its wake-up button if shown. The existing deployment is independent of this portfolio copy.

### Latent-genre explorer — interactive HTML

Search films, isolate communities, highlight genre structure and filter by IMDb vote count.
The source generators are included under `yonatan/`. The deployed map requires WebGL;
environments without it may show controls without rendering the scatter plot.

## Results

**Historical results — recovered from the deployed repository’s aggregate CSV exports; not retrained for this portfolio.**
One liked movie is held out per user; previously rated films are excluded from candidates
except for the target. All methods use the same 10,000 users and candidate universe.

| Method | Forced-choice AUC | Hit@10 | Hit@20 |
|---|---:|---:|---:|
| Popularity | 0.9306 | 0.0992 | 0.1365 |
| **Trope embeddings** | **0.8531** | **0.0273** | **0.0526** |
| Genre | 0.6755 | 0.0248 | 0.0307 |
| Random | 0.500 | 0.0006 | 0.0012 |

- Trope–Genre AUC difference: **+0.1776**, paired-bootstrap 95% CI **[0.1711, 0.1840]**.
- In the cross-genre slice: Tropes **0.845 AUC** versus Genre **0.252**.
- The Hit@10 improvement has a confidence interval that includes zero; Genre also has
  slightly better MRR and nDCG@10. Popularity is strongest overall on this evaluation.

The useful finding is **complementary narrative information**, especially when genre
overlap is weak. The cross-genre slice is defined with genre labels and deliberately
stresses the Genre baseline; it is not an independent claim of overall superiority.

## Code and documents

| Location | Contents |
|---|---|
| `itamar/` | Crawling, IMDb matching, preprocessing and bias analysis |
| `yonatan/` | Graph construction, communities, node2vec, UMAP and map generators |
| `guy/` | Recommendation, MovieLens evaluation, baselines, plots and Streamlit UI |
| `docs/final-report.pdf` | Full team report, with student IDs and private contact details removed |
| `docs/SETUP.md` | Detailed environment, inputs and execution order |
| `docs/DATA.md` | Required artifacts, alignment and data availability |
| `docs/PROVENANCE.md` | Source versions and portfolio changes |
| `data/` | Aligned final metadata, matrix, communities and embeddings |
| `output/` | Aggregate evaluation tables and figures |

## Run the interface locally

Requires Python 3.11. The final aligned application data and embeddings are included,
so you can run the interface without crawling or retraining. See [DATA.md](docs/DATA.md)
for sources and alignment details. MovieLens ratings must be acquired separately to rerun
the full evaluation.

```bash
python -m venv .venv
# Activate the environment: source .venv/bin/activate (macOS/Linux)
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-app.txt
python guy/check_vector_mapping.py
streamlit run guy/app.py
```

For the complete graph and collection pipeline, use `requirements.txt` and [SETUP.md](docs/SETUP.md).

## Team and contributions

- **Guy Scheuerman** — recommender, MovieLens evaluation, baselines, plots, metadata
  audits and Streamlit interface. Portfolio maintained on his personal account, `guyshv1`.
- **Itamar Lev Ari** — TVTropes crawling, IMDb matching, cleaning, sparse matrix and bias analysis.
- **Yonatan Zehavi** — graph modeling, community detection, embeddings, robustness checks
  and interactive community map.

## Limitations and data attribution

TVTropes annotations are crowd-sourced and uneven. IMDb matching can remain ambiguous,
and MovieLens preferences contain strong popularity effects. These limitations are examined
in the final report. TVTropes, IMDb and MovieLens/GroupLens remain the respective data sources;
the recovered project artifacts retain their original data-source attribution. No blanket license is asserted over
the team's code or third-party data.
