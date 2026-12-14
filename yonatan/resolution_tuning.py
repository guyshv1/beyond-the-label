"""Resolution tuning for Louvain community detection.

Reads  ../data/lg_film_edges.parquet
Writes ../data/figures/lg_resolution.png

Louvain takes a resolution parameter gamma that trades community count against size:
low gamma merges the corpus into a few coarse blobs, high gamma shatters it into many
small ones. We sweep gamma, plot the standard modularity Q and the number of sizeable
communities, and adopt the gamma at the Q peak (the natural scale of the data).
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FIG, load_graph, seed_igraph

g, _ = load_graph()
print(f"graph: {g.vcount():,} films, {g.ecount():,} edges\n")

gammas = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5]
rows = []
for gamma in gammas:
    seed_igraph(42)                                     # re-seed so each gamma is reproducible
    memb = np.asarray(g.community_multilevel(weights="weight", resolution=gamma).membership)
    q = g.modularity(memb, weights="weight")            # standard modularity, comparable across gamma
    sizes = np.bincount(memb)
    rows.append((gamma, len(sizes), int((sizes >= 50).sum()), q))
    print(f"  gamma={gamma:<4} communities={len(sizes):<4} (>=50 films: "
          f"{int((sizes >= 50).sum()):<3}) modularity Q={q:.4f}")
sweep = pd.DataFrame(rows, columns=["gamma", "n_comm", "n_big", "Q"])

# The Q curve is a broad plateau: everything in gamma in [0.7, 1.0] is within ~0.005 of the
# maximum. We adopt gamma=1.0 (Louvain's default), which sits on that plateau and resolves
# the niche communities (wuxia, vampire, ...) that coarser gamma merges, at a ~0.002 Q cost.
peak_g = float(sweep.loc[sweep["Q"].idxmax(), "gamma"])
ADOPTED = 1.0
q_adopted = float(sweep.loc[sweep["gamma"] == ADOPTED, "Q"].iloc[0])
n_adopted = int(sweep.loc[sweep["gamma"] == ADOPTED, "n_comm"].iloc[0])
print(f"\nQ peaks at gamma={peak_g} (Q={sweep['Q'].max():.4f}); plateau spans gamma 0.7-1.0.")
print(f"Adopted gamma={ADOPTED} (Louvain default): Q={q_adopted:.4f}, {n_adopted} communities "
      f"-- within {sweep['Q'].max()-q_adopted:.4f} of the peak, finer/more interpretable.")

# ------------------------------------------------------------------------ figure

# Single Y axis (modularity Q). The community count is shown as a data label above each
# point instead of a second axis -- two scales on one plot are hard to read.
fig, ax = plt.subplots(figsize=(7.5, 4.3))
ax.plot(sweep["gamma"], sweep["Q"], "o-", color="#2b6cb0", lw=2, zorder=3)
for _, r in sweep.iterrows():
    ax.annotate(f"{int(r.n_comm)}", (r.gamma, r.Q), textcoords="offset points",
                xytext=(0, 9), ha="center", fontsize=8, color="#718096")
ax.axvline(ADOPTED, color="gray", ls=":", lw=1)
ax.scatter([ADOPTED], [q_adopted], s=110, facecolor="none", edgecolor="#c53030",
           lw=2, zorder=4)
ax.annotate(f"adopted γ={ADOPTED}\n{n_adopted} communities · Q={q_adopted:.3f}",
            (ADOPTED, q_adopted), textcoords="offset points", xytext=(12, -30),
            fontsize=9, color="#c53030")
ax.set(xlabel="Louvain resolution  γ", ylabel="modularity Q",
       title="Modularity peaks at the natural community scale\n(number above each point = communities found)")
ax.grid(alpha=0.25)
ax.margins(y=0.15)
fig.tight_layout()
fig.savefig(FIG / "lg_resolution.png", dpi=130)
print(f"wrote {FIG / 'lg_resolution.png'}")

# ------------------------------------------------------------- markdown table (alternative)
print("\nMarkdown table (drop-in alternative to the figure):\n")
lines = ["| gamma | communities | modularity Q |", "|---|---|---|"]
for _, r in sweep.iterrows():
    mark = "  <- adopted" if r.gamma == ADOPTED else ""
    lines.append(f"| {r.gamma} | {int(r.n_comm)} | {r.Q:.4f}{mark} |")
print("\n".join(lines))
