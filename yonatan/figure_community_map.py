"""Clean single-panel node2vec map coloured by community, with names on the islands.

Reads  ../data/lg_embedding.parquet, ../data/lg_community_names.csv
Writes ../data/figures/lg_community_map.png

A polished replacement for the two-panel money-shot: just the community colouring (the genre
panel was a lossy single-label view; the community-vs-genre comparison lives in the heatmap).
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import DATA, FIG

emb = pd.read_parquet(DATA / "lg_embedding.parquet")
names = dict(pd.read_csv(DATA / "lg_community_names.csv")[["community", "name"]].values)

palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2",
           "#7f7f7f", "#bcbd22", "#17becf", "#aec7e8", "#ffbb78", "#98df8a", "#ff9896",
           "#c5b0d5", "#c49c94", "#f7b6d2", "#c7c7c7", "#dbdb8d", "#9edae5"]
order = emb["community"].value_counts().index.tolist()   # largest first

fig, ax = plt.subplots(figsize=(13, 9))
for rank, c in enumerate(order):
    sub = emb[emb["community"] == c]
    ax.scatter(sub["n2v_x"], sub["n2v_y"], s=3, alpha=0.45, linewidths=0,
               color=palette[rank % len(palette)])

# label each sizeable community at the median of its points (a white halo keeps text legible)
for c in order:
    sub = emb[emb["community"] == c]
    if len(sub) < 50 or c not in names:
        continue
    ax.annotate(names[c], (sub["n2v_x"].median(), sub["n2v_y"].median()),
                fontsize=9, fontweight="bold", ha="center", va="center", color="#111",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.72))

ax.set(xticks=[], yticks=[],
       title="Film map (node2vec / UMAP), coloured by trope community")
for spine in ax.spines.values():
    spine.set_visible(False)
fig.tight_layout()
fig.savefig(FIG / "lg_community_map.png", dpi=150)
print(f"wrote {FIG / 'lg_community_map.png'}  ({len(order)} communities)")
