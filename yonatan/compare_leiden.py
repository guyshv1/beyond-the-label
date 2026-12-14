"""Robustness check: Louvain vs Leiden on the film-film graph.

Reads  ../data/lg_film_edges.parquet
Prints modularity, community counts, agreement, and the decisive test -- how many
communities are INTERNALLY DISCONNECTED (Louvain can produce these; Leiden guarantees it
cannot). That is the concrete question behind "would Leiden do better".
"""

import numpy as np
import leidenalg as la
from sklearn.metrics import adjusted_mutual_info_score as ami

from common import load_graph, seed_igraph

seed_igraph(42)
g, _ = load_graph()
print(f"graph: {g.vcount():,} films, {g.ecount():,} edges\n")


def disconnection(memb):
    """How many communities are not internally connected, and how many films sit in them."""
    memb = np.asarray(memb)
    bad, bad_films, worst = 0, 0, (None, 1)
    for c in np.unique(memb):
        verts = np.where(memb == c)[0]
        ncomp = len(g.induced_subgraph(verts.tolist()).connected_components(mode="weak"))
        if ncomp > 1:
            bad += 1
            bad_films += len(verts)
            if ncomp > worst[1]:
                worst = (c, ncomp)
    return bad, bad_films, worst


# ------------------------------------------------------------ Louvain
louv = np.asarray(g.community_multilevel(weights="weight").membership)
qL = g.modularity(louv, weights="weight")
bL, bfL, worstL = disconnection(louv)
print("LOUVAIN (course method)")
print(f"  communities        : {louv.max() + 1}")
print(f"  modularity Q        : {qL:.4f}")
print(f"  disconnected comms  : {bL}  (covering {bfL:,} films)")
if worstL[0] is not None:
    print(f"  worst case          : community {worstL[0]} splits into {worstL[1]} graph pieces")

# ------------------------------------------------------------ Leiden
part = la.find_partition(g, la.ModularityVertexPartition, weights="weight",
                         seed=42, n_iterations=-1)
leid = np.asarray(part.membership)
qLe = g.modularity(leid, weights="weight")
bLe, bfLe, worstLe = disconnection(leid)
print("\nLEIDEN (extension)")
print(f"  communities        : {leid.max() + 1}")
print(f"  modularity Q        : {qLe:.4f}")
print(f"  disconnected comms  : {bLe}  (covering {bfLe:,} films)")

# ------------------------------------------------------------ agreement
print(f"\nAGREEMENT  AMI(Louvain, Leiden) = {ami(louv, leid):.3f}  "
      f"(1 = identical partitions)")
print(f"modularity gain Leiden-Louvain = {qLe - qL:+.4f}")

print("\nVERDICT")
if bL == 0:
    print("  Louvain produced NO internally-disconnected communities here -> Leiden's main")
    print("  guarantee buys nothing on this graph; the two are essentially interchangeable.")
else:
    print(f"  Louvain left {bL} disconnected communities ({bfL:,} films); Leiden fixes these by")
    print("  construction -> a concrete reason to prefer/report Leiden as the robustness check.")
