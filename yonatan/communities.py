"""Step 3: Louvain community detection on the film-film graph (course-first).

Reads  ../data/lg_film_edges.parquet, ../data/matrix.npz.zip,
       ../data/films.parquet, ../data/tropes.parquet
Writes ../data/lg_communities.parquet     (film, title, community)
       ../data/lg_community_profile.md     interpretation table
       ../data/figures/lg_genre_heatmap.png, ../data/figures/lg_entropy_null.png

Everything here is a method named in the course summary:
  - Community detection: Louvain (Week 3, Method 4), greedy modularity maximisation.
  - Quality: Modularity Q (Week 3) with the Configuration-Model null; Q in 0.3-0.7
    signals genuine community structure.
  - Central films: PageRank (Week 4) on the weighted graph, not an external field.
  - "Do communities equal genre?": Information Gain (Week 2, decision-tree entropy) -- how
    much a film's community reduces the entropy of its genre -- plus Evaluation-using-
    Semantics (genre mix inside communities vs a null).
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import DATA, FIG, load_matrix, load_graph, seed_igraph, top_tropes

rng = np.random.default_rng(42)
seed_igraph(42)

# ------------------------------------------------------------------ load

M, films, tropes = load_matrix()
films = films.copy()
nf = len(films)
g, _ = load_graph()
print(f"graph            : {g.vcount():,} films, {g.ecount():,} edges (Vertex-Similarity projection)")

# ------------------------------------------------------ Louvain + Modularity

# community_multilevel IS Louvain: local modularity moves, then collapse to super-nodes,
# repeat. Called at the default resolution (gamma=1.0); resolution_tuning.py sweeps gamma
# and shows 1.0 is the modularity peak.
louv = g.community_multilevel(weights="weight")
comm = np.asarray(louv.membership)
Q = g.modularity(comm, weights="weight")

# Relabel communities largest-first so "community 0" is the biggest.
order = np.argsort(-np.bincount(comm))
relabel = np.empty_like(order)
relabel[order] = np.arange(len(order))
comm = relabel[comm]
sizes = np.bincount(comm)
strong = "strong" if 0.3 <= Q <= 0.7 else "weak/degenerate"
print(f"Louvain          : {len(sizes):,} communities, modularity Q={Q:.4f} "
      f"({strong}; course rule: 0.3-0.7 = real structure)")
print(f"  sizes (top 8)  : {', '.join(f'{s:,}' for s in sizes[:8])}")

# PageRank on the weighted graph -> the most central film in each community.
pr = np.asarray(g.pagerank(weights="weight"))

films["community"] = comm
films[["film", "title", "community"]].to_parquet(DATA / "lg_communities.parquet", index=False)

# ------------------------------------------------- interpret big communities

TOP = int((sizes >= 50).sum())
profile = []
for c in range(TOP):
    rows = np.where(comm == c)[0]
    sub = films.iloc[rows]
    central = sub.assign(pr=pr[rows]).nlargest(6, "pr")["title"]      # PageRank-central
    known = sub.loc[sub["votes"].notna()].nlargest(6, "votes")["title"]  # best-known
    gsub = sub.loc[sub["genres"] != "", "genres"].str.split(",").explode()
    profile.append({
        "community": c, "size": len(rows),
        "tropes": ", ".join(top_tropes(M, tropes, rows, 10)),
        "central": " | ".join(t for t in central if t),
        "known": " | ".join(t for t in known if t),
        "genres": ", ".join(f"{k} {100*v:.0f}%" for k, v in
                            gsub.value_counts(normalize=True).head(4).items()),
    })
    print(f"\n[community {c}]  {len(rows):,} films")
    print(f"  top tropes  : {profile[-1]['tropes']}")
    print(f"  central (PR): {profile[-1]['central']}")
    print(f"  genres      : {profile[-1]['genres']}")

# ---------------------------------------- genre labels for the evaluation
# Genres only exist for IMDb-matched films. gmask selects them; cm is the community label
# restricted to those films (used by the entropy / Information-Gain metric below).
gmask = films["genres"] != ""
cm = comm[gmask.to_numpy()].astype(np.int64)
K = cm.max() + 1

# ---------------------------------------- Evaluation using Semantics (genre mix)

film_genres = films.loc[gmask, "genres"].str.split(",").tolist()
gmap = {gname: i for i, gname in enumerate(sorted({x for L in film_genres for x in L}))}
film_gidx = [np.fromiter((gmap[x] for x in L), int) for L in film_genres]
NG, MIN_C = len(gmap), 30
# Flatten films into (film, genre) pairs once; a permutation then only re-indexes them, so
# each of the 500 null draws is a single bincount instead of a Python loop over 18k films.
pair_film = np.repeat(np.arange(len(film_gidx)), [len(x) for x in film_gidx])
pair_genre = np.concatenate(film_gidx)


def genre_entropy(labels):
    """Unweighted mean over communities (>= MIN_C films) of the Shannon entropy of their
    genre mix. Low = communities concentrate genres; unweighted so a small pure theme is
    not drowned by the big blob, which also gives the permutation null real variance."""
    counts = np.bincount(labels[pair_film] * NG + pair_genre,
                         minlength=K * NG).reshape(K, NG).astype(float)
    sizes = np.bincount(labels, minlength=K)
    counts = counts[sizes >= MIN_C]
    p = counts / counts.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.where(p > 0, p * np.log2(p), 0.0).sum(axis=1)
    return h.mean()


obs = genre_entropy(cm)
null = np.array([genre_entropy(rng.permutation(cm)) for _ in range(500)])
z_ent = (obs - null.mean()) / null.std()
print(f"genre entropy    : observed {obs:.3f} bits, null {null.mean():.3f}+-{null.std():.3f}, "
      f"z={z_ent:+.1f}, p={(null <= obs).mean():.3f}")

# Information Gain (course: decision-tree entropy). Permuting community labels makes each
# community a random slice of the corpus, so the null mean entropy ~ H(genre) (genre entropy
# with no community info); the observed within-community entropy is H(genre | community).
# Their difference is the genre information a film's community carries.
H_genre = null.mean()
IG = H_genre - obs
print(f"Information Gain : H(genre)~{H_genre:.3f}, H(genre|comm)={obs:.3f}, IG={IG:.3f} bits "
      f"({100*IG/H_genre:.1f}% of genre entropy; random ~0%, genre-reproducing ~100%)")

# ------------------------------------------------------------------------ figures

allg = films.loc[gmask, "genres"].str.split(",").explode()
topg = allg.value_counts().head(12).index.tolist()
H = np.zeros((TOP, len(topg)))
for c in range(TOP):
    gs = films.loc[gmask.to_numpy() & (comm == c), "genres"].str.split(",").explode()
    vc = gs.value_counts(normalize=True)
    H[c] = [vc.get(gname, 0.0) for gname in topg]
fig, ax = plt.subplots(figsize=(11, 0.5 * TOP + 2))
im = ax.imshow(H, aspect="auto", cmap="magma")
ax.set(xticks=range(len(topg)), yticks=range(TOP),
       yticklabels=[f"C{c} (n={sizes[c]:,})" for c in range(TOP)],
       xlabel="IMDb genre", title="Evaluation using semantics: genre mix within communities")
ax.set_xticklabels(topg, rotation=45, ha="right")
for c in range(TOP):
    for k in range(len(topg)):
        if H[c, k] >= .12:
            ax.text(k, c, f"{100*H[c,k]:.0f}", ha="center", va="center",
                    color="white" if H[c, k] < .35 else "black", fontsize=8)
fig.colorbar(im, label="share of community")
fig.tight_layout()
fig.savefig(FIG / "lg_genre_heatmap.png", dpi=130)
print(f"\nwrote {FIG / 'lg_genre_heatmap.png'}")

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.hist(null, bins=30, color="#a0aec0", label="genre-label permutation null")
ax.axvline(obs, color="#c53030", lw=2, label=f"observed ({obs:.2f} bits)")
ax.set(xlabel="mean within-community genre entropy (bits)", ylabel="permutations",
       title=f"Communities concentrate genre more than chance (z={z_ent:+.1f})")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "lg_entropy_null.png", dpi=130)
print(f"wrote {FIG / 'lg_entropy_null.png'}")

# ------------------------------------------------------------------ profile table

lines = ["# Community profiles (Louvain)\n",
         f"Louvain on the {g.ecount():,}-edge Vertex-Similarity graph: **{len(sizes)} "
         f"communities**, modularity **Q={Q:.3f}** ({strong}).\n",
         f"Information Gain of genre from community = **{IG:.2f} bits** "
         f"({100*IG/H_genre:.0f}% of the {H_genre:.2f}-bit genre entropy): within-community "
         f"genre entropy {obs:.2f} vs null {H_genre:.2f} (z={z_ent:+.1f}) -> communities "
         f"carry genre signal but do not reproduce genre.\n",
         "| C | films | distinctive tropes (lift) | central films (PageRank) | genre mix |",
         "|---|---|---|---|---|"]
for p in profile:
    lines.append(f"| {p['community']} | {p['size']:,} | {p['tropes']} | {p['central']} "
                 f"| {p['genres']} |")
(DATA / "lg_community_profile.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"wrote {DATA / 'lg_community_profile.md'}")
