"""Extra: interactive node2vec map (zoom + hover + an IMDb-votes filter slider).

Reads  ../data/lg_embedding.parquet, ../data/films.parquet,
       ../data/matrix.npz.zip, ../data/tropes.parquet
Writes ../data/lg_interactive_map.html   self-contained; double-click to open.

Standalone: only needs the saved 2D coordinates, never re-runs node2vec. The votes slider is
a pure DISPLAY filter -- positions, colours and communities are unchanged, it just hides dots
whose film has fewer than the chosen number of IMDb votes (drag to set the threshold).
"""

import json

import numpy as np
import pandas as pd
import plotly

from common import DATA, load_matrix, top_tropes

# ------------------------------------------------------------------ load

# emb rows are in films.parquet order, so their positions line up with the matrix rows.
emb = pd.read_parquet(DATA / "lg_embedding.parquet")
M, films_all, tropes = load_matrix()
df = emb.merge(films_all[["film", "year", "rating", "votes", "genres", "n_tropes"]],
               on="film", how="left")
comm = df["community"].to_numpy()
label = {c: top_tropes(M, tropes, np.where(comm == c)[0], 1)[0] for c in np.unique(comm)}

# ------------------------------------------------------------ hover text + votes

def fmt(r):
    yr = "" if pd.isna(r.year) else f"{int(r.year)}"
    rt = "" if pd.isna(r.rating) else f" ★{r.rating}"
    vt = "no votes" if pd.isna(r.votes) else f"{int(r.votes):,} votes"
    return (f"<b>{r.title or r.film}</b><br>"
            f"community C{r.community}: {label[r.community]}<br>"
            f"genres: {r.genres or '—'}<br>"
            f"{yr}{rt} · {vt} · {r.n_tropes} tropes")

df["hover"] = df.apply(fmt, axis=1)
df["v"] = df["votes"].fillna(0).astype(int)                  # NaN votes -> 0 -> filtered out above 0

# ------------------------------------------------ per-community trace data (for JS)

palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2",
           "#7f7f7f", "#bcbd22", "#17becf", "#aec7e8", "#ffbb78", "#98df8a", "#ff9896",
           "#c5b0d5", "#c49c94", "#f7b6d2", "#c7c7c7", "#dbdb8d", "#9edae5"]
sizes = df["community"].value_counts()
traces = []
for rank, c in enumerate(sizes.index):
    sub = df[df["community"] == c]
    traces.append({
        "name": f"C{c} · {label[c]} ({len(sub):,})",
        "x": sub["n2v_x"].round(3).tolist(),
        "y": sub["n2v_y"].round(3).tolist(),
        "votes": sub["v"].tolist(),
        "text": sub["hover"].tolist(),
        "color": palette[rank % len(palette)],
    })

STOPS = [0, 100, 250, 500, 1000, 2500, 5000, 10000, 25000, 50000,
         100000, 250000, 500000, 1000000, 2000000]
layout = {
    "title": {"text": "Film map (node2vec) — scroll to zoom, drag to pan, hover for the "
                       "film; use the slider to keep only well-voted films"},
    "paper_bgcolor": "white", "plot_bgcolor": "white", "height": 820, "autosize": True,
    "dragmode": "pan",                                    # click-drag pans; scroll wheel zooms
    "xaxis": {"visible": False}, "yaxis": {"visible": False, "scaleanchor": "x", "scaleratio": 1},
    "legend": {"title": {"text": "Louvain community"}, "font": {"size": 10},
               "itemsizing": "constant"},
    "margin": {"l": 10, "r": 10, "t": 60, "b": 10}}

# ------------------------------------------------------------------ assemble HTML

TEMPLATE = """<!doctype html><html><head><meta charset="utf-8">
<script>__PLOTLYJS__</script>
<style>
 body{font-family:system-ui,Arial,sans-serif;margin:0;padding:10px 14px}
 #controls{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:6px}
 #slider{width:420px}
 #readout{font-size:14px}
 #readout b{color:#c53030}
</style></head><body>
<div id="controls">
 <label>Minimum IMDb votes:</label>
 <input id="slider" type="range" min="0" max="__MAXIDX__" value="0" step="1">
 <span id="readout"></span>
</div>
<div id="plot"></div>
<script>
const DATA=__DATA__, STOPS=__STOPS__, LAYOUT=__LAYOUT__, TOTAL=__TOTAL__;
const base=DATA.map(t=>({x:t.x,y:t.y,text:t.text,name:t.name,mode:'markers',type:'scattergl',
  marker:{size:4,color:t.color,opacity:0.65,line:{width:0}},hovertemplate:'%{text}<extra></extra>'}));
Plotly.newPlot('plot',base,LAYOUT,{scrollZoom:true,responsive:true});
function update(idx){
  const thr=STOPS[idx]; const xs=[],ys=[],txt=[]; let shown=0;
  for(const t of DATA){const x=[],y=[],tx=[];
    for(let i=0;i<t.x.length;i++){if(t.votes[i]>=thr){x.push(t.x[i]);y.push(t.y[i]);tx.push(t.text[i]);}}
    xs.push(x);ys.push(y);txt.push(tx);shown+=x.length;}
  Plotly.restyle('plot',{x:xs,y:ys,text:txt});
  document.getElementById('readout').innerHTML=
    '&ge; <b>'+thr.toLocaleString()+'</b> votes &mdash; '+shown.toLocaleString()+
    ' of '+TOTAL.toLocaleString()+' films shown';
}
document.getElementById('slider').oninput=e=>update(+e.target.value);
update(0);
</script></body></html>"""

html = (TEMPLATE
        .replace("__PLOTLYJS__", plotly.offline.get_plotlyjs())
        .replace("__DATA__", json.dumps(traces))
        .replace("__STOPS__", json.dumps(STOPS))
        .replace("__LAYOUT__", json.dumps(layout))
        .replace("__MAXIDX__", str(len(STOPS) - 1))
        .replace("__TOTAL__", str(len(df))))

out = DATA / "lg_interactive_map.html"
out.write_text(html, encoding="utf-8")
print(f"wrote {out}  ({out.stat().st_size/1e6:.1f} MB, {len(df):,} films, "
      f"{df['community'].nunique()} communities, votes slider {STOPS[0]}..{STOPS[-1]:,})")
