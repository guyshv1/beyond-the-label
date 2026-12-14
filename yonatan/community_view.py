"""Inspect ONE community: its genre mix and a film-by-film genre table.

Usage: python community_view.py [community_id]
       (no id -> auto-picks the 'wuxia' community as a demo)

Reads  ../data/lg_communities.parquet, ../data/films.parquet,
       ../data/matrix.npz.zip, ../data/tropes.parquet
Writes ../data/figures/community_<c>_genres.png   genre-frequency bar
       ../data/community_<c>_films.html            sortable film x genre table
"""

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import DATA, FIG, load_matrix, top_tropes

M, films, tropes = load_matrix()
comm = pd.read_parquet(DATA / "lg_communities.parquet")["community"].to_numpy()
films = films.assign(community=comm)


def top_trope(c):
    return top_tropes(M, tropes, np.where(comm == c)[0], 1)[0]


# choose community
if len(sys.argv) > 1:
    C = int(sys.argv[1])
else:
    C = next((c for c in np.unique(comm) if top_trope(c) == "wuxia"), int(comm[0]))
sub = films[films["community"] == C].copy()
label = top_trope(C)
print(f"community {C}  ('{label}')  -- {len(sub):,} films")

# ------------------------------------------------------- genre mix (aggregate)

gexp = sub.loc[sub["genres"] != "", "genres"].str.split(",").explode()
vc = gexp.value_counts()
share = 100 * vc / (sub["genres"] != "").sum()
print("genre mix:", ", ".join(f"{g} {s:.0f}%" for g, s in share.head(6).items()))

fig, ax = plt.subplots(figsize=(7, 4.5))
vc.head(12)[::-1].plot.barh(ax=ax, color="#2b6cb0")
ax.set(xlabel="films in community with this genre",
       title=f"Community {C} ('{label}', n={len(sub):,}) — genre mix")
for i, v in enumerate(vc.head(12)[::-1]):
    ax.text(v, i, f" {v}", va="center", fontsize=8)
fig.tight_layout()
png = FIG / f"community_{C}_genres.png"
fig.savefig(png, dpi=130)
print(f"wrote {png}")

# ------------------------------------------------- film-by-film table (HTML)

sub = sub.sort_values("votes", ascending=False, na_position="last")
palette = ["#2b6cb0", "#c53030", "#2f855a", "#b7791f", "#6b46c1", "#00838f", "#d53f8c",
           "#4a5568", "#9c4221", "#276749"]
gcolors = {g: palette[i % len(palette)] for i, g in enumerate(vc.index)}


def chips(gstr):
    if not gstr:
        return '<span style="color:#aaa">—</span>'
    return " ".join(f'<span style="background:{gcolors.get(g,"#888")};color:#fff;'
                    f'padding:1px 6px;border-radius:8px;font-size:11px">{g}</span>'
                    for g in gstr.split(","))


rows = "\n".join(
    f"<tr><td>{r.title or r.film}</td><td>{'' if pd.isna(r.year) else int(r.year)}</td>"
    f"<td>{'' if pd.isna(r.rating) else r.rating}</td>"
    f"<td data-v='{0 if pd.isna(r.votes) else int(r.votes)}'>"
    f"{'' if pd.isna(r.votes) else format(int(r.votes), ',')}</td>"
    f"<td>{chips(r.genres)}</td></tr>"
    for r in sub.itertuples(index=False))

html = f"""<!doctype html><meta charset="utf-8">
<style>
 body{{font-family:system-ui,Arial;margin:16px}}
 table{{border-collapse:collapse;width:100%}}
 th,td{{padding:5px 9px;border-bottom:1px solid #eee;text-align:left;font-size:13px}}
 th{{cursor:pointer;background:#f7fafc;position:sticky;top:0}}
 th:hover{{background:#edf2f7}}
</style>
<h2>Community {C} · '{label}' — {len(sub):,} films</h2>
<p>Genre mix: {', '.join(f'{g} {s:.0f}%' for g, s in share.head(6).items())}. Click a header to sort.</p>
<table id="t"><thead><tr>
<th>Title</th><th>Year</th><th>Rating</th><th data-num>Votes</th><th>Genres</th>
</tr></thead><tbody>
{rows}
</tbody></table>
<script>
document.querySelectorAll('#t th').forEach((th,i)=>th.onclick=()=>{{
 const tb=document.querySelector('#t tbody'), rows=[...tb.rows];
 const num=th.hasAttribute('data-num');
 const val=r=>num?+r.cells[i].firstChild?.dataset?.v||+r.cells[i].textContent.replace(/[^0-9.]/g,'')||0
                  :r.cells[i].textContent.toLowerCase();
 const asc=th.asc=!th.asc;
 rows.sort((a,b)=>{{const x=val(a),y=val(b);return (x<y?-1:x>y?1:0)*(asc?1:-1)}});
 rows.forEach(r=>tb.appendChild(r));
}});
</script>"""

out = DATA / f"community_{C}_films.html"
out.write_text(html, encoding="utf-8")
print(f"wrote {out}  ({len(sub):,} films)")
