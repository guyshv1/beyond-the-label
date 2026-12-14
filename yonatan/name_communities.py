"""Assign human names to the Louvain communities and save the mapping.

Reads  ../data/lg_communities.parquet, ../data/films.parquet, ../data/matrix.npz.zip,
       ../data/tropes.parquet
Writes ../data/lg_community_names.csv     (community, name, kind, size)
       ../data/lg_community_named.md       named interpretation table

Names are assigned by reading each community's distinctive tropes + central films + genre
mix (see lg_community_profile.md). 'kind' flags whether a community is a sharp thematic
niche or a broad mainstream mass (whose top trope is generic, e.g. titledrop / shoutout).
"""

import numpy as np
import pandas as pd

from common import DATA, load_matrix, top_tropes

# !! RE-CURATE AFTER EVERY RE-RUN !! These names are keyed by community ID, and Louvain
# assigns fresh IDs on new data -- so "community 5" will NOT be the same cluster next time.
# After re-running the pipeline, open data/lg_community_profile.md (distinctive tropes +
# central films + genre mix per community) and rewrite this dict. Any community left out of
# NAMES falls back to its top distinctive trope (an honest provisional label), never a stale
# name from the previous data.
# Curated 2026-08-21 for the 22,710-film data (animation + series-contamination removed). IDs
# are fresh from THIS Louvain run -- see data/lg_community_profile.md. Louvain relabels
# largest-first, so any data change reshuffles the IDs: NOT the same numbers as earlier runs.
NAMES = {
    0:  ("Horror / dark thriller",            "niche"),
    1:  ("General / mainstream drama",        "broad"),
    2:  ("Biopic / period drama",             "broad"),
    3:  ("Superhero / blockbuster franchise", "niche"),
    4:  ("Comedy-drama / romance",            "broad"),
    5:  ("Animation / family",                "niche"),
    6:  ("Crime / villainy",                  "niche"),
    7:  ("Book & comic adaptations",          "niche"),
    8:  ("Documentary / archival",            "niche"),
    9:  ("Science fiction / dystopia",        "niche"),
    10: ("Wuxia / martial arts",              "niche"),
    11: ("Sports films",                      "niche"),
    12: ("Miscellaneous drama",               "broad"),
    13: ("Lifetime / made-for-TV thriller",   "niche"),
    14: ("Vampire films",                     "niche"),
    15: ("Carry On / British comedy",         "niche"),
    16: ("(small residual)",                  "residual"),
}

M, films, tropes = load_matrix()
comm = pd.read_parquet(DATA / "lg_communities.parquet")["community"].to_numpy()
films = films.assign(community=comm)

rows = []
uncurated = []
for c in sorted(np.unique(comm)):
    idx = np.where(comm == c)[0]
    toptr = ", ".join(top_tropes(M, tropes, idx, 4))
    if c in NAMES:
        name, kind = NAMES[c]
    else:
        # no hand-curated name -> use the top distinctive trope as an honest placeholder
        name, kind = top_tropes(M, tropes, idx, 1)[0], "uncurated"
        uncurated.append(c)
    sub = films.iloc[idx]
    gs = sub.loc[sub["genres"] != "", "genres"].str.split(",").explode().value_counts(normalize=True)
    genres = ", ".join(f"{g} {100*s:.0f}%" for g, s in gs.head(3).items())
    rows.append((c, name, kind, len(idx), toptr, genres))

out = pd.DataFrame(rows, columns=["community", "name", "kind", "size", "top_tropes", "genres"])
out[["community", "name", "kind", "size"]].to_csv(DATA / "lg_community_names.csv", index=False)

lines = ["# Named communities (Louvain, γ=1.0, 19 communities)\n",
         f"{(out['kind']=='niche').sum()} sharp thematic niches, "
         f"{(out['kind']=='broad').sum()} broad mainstream masses.\n",
         "| C | name | kind | films | distinctive tropes | genre mix |",
         "|---|---|---|---|---|---|"]
for r in out.itertuples(index=False):
    lines.append(f"| {r.community} | **{r.name}** | {r.kind} | {r.size:,} | {r.top_tropes} | {r.genres} |")
(DATA / "lg_community_named.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

print(out[["community", "name", "kind", "size"]].to_string(index=False))
print(f"\nwrote {DATA / 'lg_community_names.csv'} and {DATA / 'lg_community_named.md'}")
if uncurated:
    print(f"\n*** {len(uncurated)} community(ies) have NO curated name: {uncurated} ***")
    print("    They are labelled by their top trope as a placeholder. Inspect")
    print("    data/lg_community_profile.md and add real names to the NAMES dict, then re-run.")
