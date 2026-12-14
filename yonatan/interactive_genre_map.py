"""Extra: interactive map with a votes filter + per-community, colour-coded genre highlighting.

Reads  ../data/lg_embedding.parquet, ../data/films.parquet, ../data/matrix.npz.zip,
       ../data/tropes.parquet, ../data/lg_communities.parquet
Writes ../data/lg_genre_map.html   self-contained; the original lg_interactive_map.html is kept.

Controls:
  - Min IMDb votes slider  : global display filter (hides films below the threshold).
  - Community legend (right): CLICK a community to isolate it (the legend list stays visible);
    the genre buttons then appear for that community.
  - Genre buttons          : each genre has its own colour; clicking one glows the isolated
    community's films that HAVE that genre in that colour. Non-matching films stay in place.

Communities are labelled by the names we assigned in lg_community_names.csv; their
characteristic tropes are still shown in the composition panel.
"""

import json
import re

import numpy as np
import pandas as pd

from common import DATA, load_matrix, top_tropes

# ------------------------------------------------------------------ load

emb = pd.read_parquet(DATA / "lg_embedding.parquet")
meta = pd.read_parquet(DATA / "films.parquet")[
    ["film", "title", "year", "rating", "votes", "genres", "n_tropes"]]
df = emb.drop(columns=["title"], errors="ignore").merge(meta, on="film")

M, _, tropes = load_matrix()
comm_row = pd.read_parquet(DATA / "lg_communities.parquet")["community"].to_numpy()

# tropes are stored squashed & lowercased ("adaptationalniceguy"); recover the original
# CamelCase from edges_raw and split it back into words ("Adaptational Nice Guy").
_c2r = dict(pd.read_parquet(DATA / "edges_raw.parquet")[["trope", "trope_raw"]]
            .drop_duplicates("trope").to_numpy())


def pretty(c):
    s = _c2r.get(c, c)
    s = re.sub(r'(?<=[a-z0-9])(?=[A-Z])', ' ', s)
    s = re.sub(r'(?<=[A-Z])(?=[A-Z][a-z])', ' ', s)
    s = re.sub(r'(?<=[A-Za-z])(?=[0-9])', ' ', s)
    return s[:1].upper() + s[1:] if s else s


# communities are labelled by the names we assigned in lg_community_names.csv
# (fall back to the most distinctive trope if a community is missing from the file)
_names = dict(pd.read_csv(DATA / "lg_community_names.csv")[["community", "name"]].values)
label = {int(c): _names.get(int(c), pretty(top_tropes(M, tropes, np.where(comm_row == c)[0], 1)[0]))
         for c in np.unique(comm_row)}
toptr = {int(c): [pretty(t) for t in top_tropes(M, tropes, np.where(comm_row == c)[0], 8)]
         for c in np.unique(comm_row)}

GENRES = df.loc[df["genres"] != "", "genres"].str.split(",").explode().value_counts().index.tolist()
gidx = {g: i for i, g in enumerate(GENRES)}
df["gcodes"] = df["genres"].map(lambda s: [gidx[g] for g in s.split(",")] if s else [])
df["v"] = df["votes"].fillna(0).astype(int)

# a distinct colour per genre (aligned to GENRES order)
GCOLORS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#46b1c4", "#f032e6",
           "#9A6324", "#469990", "#800000", "#808000", "#000075", "#e07b39", "#2e8b57",
           "#6a5acd", "#c71585", "#008080", "#b8860b", "#8b4513", "#4682b4", "#556b2f",
           "#a0522d", "#483d8b", "#8b0000", "#2f4f4f"]


def fmt(r):
    yr = "" if pd.isna(r.year) else f"{int(r.year)}"
    rt = "" if pd.isna(r.rating) else f" ★{r.rating}"
    vt = "no votes" if pd.isna(r.votes) else f"{int(r.votes):,} votes"
    return (f"<b>{r.title or r.film}</b><br>C{r.community} · {label.get(r.community, '')}<br>"
            f"genres: {r.genres or '—'}<br>{yr}{rt} · {vt}")

df["hover"] = df.apply(fmt, axis=1)

# search index: [display name, x, y] per film (title, or page name when the title is blank)
_disp = df["title"].fillna("").astype(str)
df["disp"] = _disp.where(_disp.str.len() > 0, df["film"])
search = [[n, round(float(x), 3), round(float(y), 3), h]
          for n, x, y, h in zip(df["disp"], df["n2v_x"], df["n2v_y"], df["hover"])]

# ------------------------------------------------ per-community trace data

palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2",
           "#7f7f7f", "#bcbd22", "#17becf", "#aec7e8", "#ffbb78", "#98df8a", "#ff9896",
           "#c5b0d5", "#c49c94", "#f7b6d2", "#c7c7c7", "#dbdb8d", "#9edae5"]
order = df["community"].value_counts().index.tolist()
traces = []
for rank, c in enumerate(order):
    sub = df[df["community"] == c]
    traces.append({
        "cid": int(c), "name": f"C{c} · {label.get(int(c), '')}", "n": len(sub),
        "x": sub["n2v_x"].round(3).tolist(), "y": sub["n2v_y"].round(3).tolist(),
        "v": sub["v"].tolist(), "g": sub["gcodes"].tolist(), "text": sub["hover"].tolist(),
        "color": palette[rank % len(palette)],
    })

STOPS = [0, 100, 250, 500, 1000, 2500, 5000, 10000, 25000, 50000,
         100000, 250000, 500000, 1000000, 2000000]
layout = {
    "paper_bgcolor": "white", "plot_bgcolor": "white", "autosize": True,
    "dragmode": "pan",
    "xaxis": {"visible": False}, "yaxis": {"visible": False, "scaleanchor": "x", "scaleratio": 1},
    "showlegend": False,
    "margin": {"l": 10, "r": 10, "t": 10, "b": 10}}

# ------------------------------------------------------------------ HTML

TEMPLATE = """<!doctype html><html><head><meta charset="utf-8">
<script>__PLOTLYJS__</script>
<style>
 body{font-family:system-ui,Arial,sans-serif;margin:0;padding:8px 12px}
 .row{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:5px;font-size:13px}
 #slider{width:320px}
 .gbtn{border:1.5px solid #cbd5e0;background:#fff;border-radius:12px;padding:2px 9px;font-size:12px;cursor:pointer}
 #clear{border:1px solid #c53030;color:#c53030;background:#fff;border-radius:12px;padding:2px 9px;font-size:12px;cursor:pointer}
 .rd{color:#333;font-weight:600}
 #selname{font-weight:700;font-size:13px;margin-bottom:2px}
 #plotwrap{position:relative}
 #plot{height:calc(100vh - 120px)}
 #compo{position:absolute;top:8px;left:8px;width:250px;max-height:calc(100% - 20px);overflow-y:auto;
   background:rgba(255,255,255,0.93);border:1px solid #ccc;border-radius:6px;padding:8px;z-index:5;
   display:none;box-shadow:0 1px 5px rgba(0,0,0,0.15)}
 #commlist{position:absolute;top:8px;right:8px;width:240px;max-height:calc(100% - 20px);
   overflow-y:auto;background:rgba(255,255,255,0.9);border:1px solid #ccc;border-radius:6px;
   padding:6px;z-index:5;display:flex;flex-direction:column;gap:3px}
 .clhdr{font-size:11px;color:#718096;font-weight:600;margin:0 2px 1px;text-transform:uppercase;letter-spacing:.04em}
 .clsub{font-size:10px;color:#a0aec0;margin:0 2px 6px;font-style:italic;line-height:1.3}
 .cpill{display:flex;align-items:center;gap:7px;border:1px solid #e2e8f0;border-radius:14px;
   padding:4px 11px;font-size:13px;cursor:pointer;background:#fff;width:100%;text-align:left;
   font-family:inherit;color:#1a202c;transition:background .1s}
 .cpill .dot{width:11px;height:11px;border-radius:50%;flex:0 0 auto}
 .cpill .nm{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
 .cpill .sz{color:#a0aec0;font-size:11px}
 .cpill:hover{background:#f1f5f9}
 .cpill.sel{font-weight:600;border-color:transparent}
 .cpill.sel .dot{display:none}
 .cpill.sel .sz{color:inherit;opacity:.7}
 #votesbox{position:absolute;left:50%;transform:translateX(-50%);bottom:3px;background:rgba(255,255,255,0.93);
   border:1px solid #ccc;border-radius:8px;padding:5px 14px;z-index:5;display:flex;align-items:center;gap:10px;
   box-shadow:0 1px 5px rgba(0,0,0,0.12)}
 #votesbox #slider{width:300px}
 #votesrd{font-size:11px;color:#c53030;font-weight:600;white-space:nowrap;display:inline-block;width:150px;text-align:left}
 .trchip{display:inline-block;background:#edf2f7;border:1px solid #dbe2ea;border-radius:12px;padding:2px 10px;font-size:13.5px;color:#2d3748}
 #q{font-size:14px;padding:6px 16px;border:1px solid #cbd5e0;border-radius:18px;width:320px;font-family:inherit}
 #qwrap{position:relative;display:inline-block}
 #qmenu{position:absolute;top:100%;left:0;margin-top:2px;width:320px;background:#fff;border:1px solid #cbd5e0;
   border-radius:6px;box-shadow:0 2px 8px rgba(0,0,0,0.15);z-index:20;display:none;max-height:200px;overflow-y:auto}
 #qmenu .qitem{padding:5px 12px;font-size:13px;cursor:pointer;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
 #qmenu .qitem:hover,#qmenu .qitem.active{background:#ebf3ff}
 #qx{border:none;background:none;font-size:17px;color:#aaa;cursor:pointer;padding:0 4px;line-height:1}
 #qx:hover{color:#c53030}
 /* onboarding coach-marks */
 #coachring{position:fixed;border:3px solid #2b6cb0;border-radius:10px;box-shadow:0 0 0 9999px rgba(0,0,0,0.34);
   z-index:40;pointer-events:none;display:none}
 #coach{position:fixed;max-width:250px;background:#2b6cb0;color:#fff;border-radius:10px;padding:12px 14px;
   font-size:13px;line-height:1.42;z-index:41;box-shadow:0 6px 20px rgba(0,0,0,0.32);display:none}
 #coach b{color:#fff}
 #coach .cnav{display:flex;justify-content:space-between;align-items:center;margin-top:11px;gap:10px}
 #coach .cstep{font-size:11px;opacity:.85}
 #coach .cbtn{background:#fff;color:#2b6cb0;border:none;border-radius:14px;padding:4px 15px;font-size:12px;
   font-weight:700;cursor:pointer;font-family:inherit}
 #coach .cskip{background:none;border:none;color:#cfe0f5;font-size:11px;cursor:pointer;font-family:inherit}
</style></head><body>
<div class="row" style="justify-content:center">
 <span id="qwrap">
  <input id="q" type="text" placeholder="Search a film…" autocomplete="off">
  <div id="qmenu"></div>
 </span>
 <button id="qx" title="clear search">×</button>
 <span id="qrd" style="font-size:12px;color:#2b6cb0;font-weight:600"></span>
</div>
<div class="row" style="justify-content:center;color:#888;font-size:11px;margin-top:-2px">
 Click a community (right) to isolate + highlight by genre; votes slider bottom.
</div>
<div id="plotwrap">
 <div id="compo">
  <div id="selname"></div>
  <div style="font-size:11px;color:#555">Highlight by genre:</div>
  <div id="genres" style="margin:3px 0"></div>
  <div><button id="clear">clear</button> <span id="genrerd" style="font-size:11px;color:#333;font-weight:600"></span></div>
  <hr style="border:none;border-top:1px solid #e5e5e5;margin:7px 0">
  <div id="cstats"></div>
 </div>
 <div id="commlist"></div>
 <div id="votesbox">
  <span style="font-size:11px;font-weight:600;color:#444">Min IMDb votes</span>
  <input id="slider" type="range" min="0" max="__MAXIDX__" value="0" step="1">
  <span id="votesrd"></span>
 </div>
 <div id="plot"></div>
</div>
<div id="coachring"></div>
<div id="coach"></div>
<script>
const DATA=__DATA__, GENRES=__GENRES__, GCOLORS=__GCOLORS__, STOPS=__STOPS__, LAYOUT=__LAYOUT__, TOPTR=__TOPTROPES__, SEARCH=__SEARCH__;
let THR=0, SEL=null, selCnt={}; const ACT=new Set();
const NRING=6;   // up to 6 concentric genre rings per film
// traces 0..NRING-1 = glow rings (behind the dots); traces NRING.. = communities
const rings=Array.from({length:NRING},()=>({x:[],y:[],mode:'markers',type:'scattergl',
  hoverinfo:'skip',showlegend:false,marker:{size:6,opacity:1,color:'#fff',line:{width:0}}}));
const base=DATA.map(t=>({x:t.x,y:t.y,text:t.text,name:t.name,mode:'markers',type:'scattergl',
  marker:{size:4,color:t.color,opacity:0.85,line:{width:0}},hovertemplate:'%{text}<extra></extra>'}));
const gd=document.getElementById('plot');
const smark={x:[],y:[],text:[],mode:'markers',type:'scattergl',hoverinfo:'skip',showlegend:false,
  marker:{symbol:'circle-open',size:16,color:'#111',line:{width:2.5}}};
const SIDX=NRING+DATA.length;        // search-marker trace (drawn last, on top)
const BIDX=[...Array(SIDX).keys()];   // every trace render() touches (rings + communities)
Plotly.newPlot(gd,[...rings,...base,smark],LAYOUT,{scrollZoom:true,responsive:true});

function render(){
  const selT = SEL===null?null:DATA.find(d=>d.cid===SEL);
  // For each film, its matched genres are stacked as fixed-width bands (a "layer" each). Band
  // sizes are FIXED (8,12,16,...), independent of how many genres are selected -- so toggling
  // one genre never resizes another's band.
  const lx=Array.from({length:NRING},()=>[]),
        ly=Array.from({length:NRING},()=>[]),
        lc=Array.from({length:NRING},()=>[]);
  const hi=new Set();
  if(selT && ACT.size>0){
    for(let i=0;i<selT.x.length;i++){ if(selT.v[i]>=THR){
      const matched=selT.g[i].filter(g=>ACT.has(g)).sort((a,b)=>a-b);  // deterministic per film
      if(matched.length) hi.add(i);
      for(let L=0; L<matched.length && L<NRING; L++){
        lx[L].push(selT.x[i]); ly[L].push(selT.y[i]); lc[L].push(GCOLORS[matched[L]]);
      }
    }}
  }
  // emit glow traces biggest-first (bottom): array position p -> layer NRING-1-p
  const gx=[],gy=[],gsize=[],gcol=[];
  for(let p=0;p<NRING;p++){const L=NRING-1-p;
    gx.push(lx[L]); gy.push(ly[L]); gsize.push(8+4*L); gcol.push(lc[L]);}
  // community dots: isolate the selected one (others -> legendonly), filter by votes
  const cx=[],cy=[],ct=[],vis=[]; let shown=0;
  for(const t of DATA){const isSel=(SEL===null||SEL===t.cid); const X=[],Y=[],T=[];
    for(let i=0;i<t.x.length;i++){ if(t.v[i]>=THR){X.push(t.x[i]);Y.push(t.y[i]);T.push(t.text[i]);}}
    if(isSel) shown+=X.length;
    cx.push(X);cy.push(Y);ct.push(T); vis.push(isSel);}   // isolate: hide non-selected communities
  Plotly.restyle(gd,{
    x:[...gx,...cx], y:[...gy,...cy],
    text:[...gx.map(a=>new Array(a.length).fill('')),...ct],
    visible:[...Array(NRING).fill(true),...vis],
    'marker.size':[...gsize,...DATA.map(()=>4)],
    'marker.color':[...gcol,...DATA.map(t=>t.color)]}, BIDX);
  // genre-composition panel for the isolated community (bars, NOT a pie: films are multi-genre)
  const compo={}; let compoN=0;
  if(selT) for(let i=0;i<selT.x.length;i++){ if(selT.v[i]>=THR){compoN++; selT.g[i].forEach(g=>compo[g]=(compo[g]||0)+1);} }
  updateCompo(compo,compoN);
  document.getElementById('votesrd').innerHTML='&ge; '+fmtN(THR)+' votes · '+shown.toLocaleString()+' films';
  document.getElementById('genrerd').textContent=(SEL===null||ACT.size===0)?'':
    [...ACT].map(g=>GENRES[g]).join(' / ')+' — '+hi.size.toLocaleString()+' highlighted';
}

function buildGenres(){
  const box=document.getElementById('genres'); box.innerHTML=''; ACT.clear();
  const compo=document.getElementById('compo');
  if(SEL===null){compo.style.display='none';return;}
  const t=DATA.find(d=>d.cid===SEL);
  document.getElementById('selname').textContent=t.name.split(' (')[0];
  compo.style.display='block';
  selCnt={}; t.g.forEach(codes=>codes.forEach(c=>selCnt[c]=(selCnt[c]||0)+1));
  Object.keys(selCnt).map(Number).sort((a,b)=>selCnt[b]-selCnt[a]).forEach(ci=>{
    const b=document.createElement('button');b.textContent=GENRES[ci];b.className='gbtn';
    b.style.borderColor=GCOLORS[ci];
    b.onclick=()=>{if(ACT.has(ci)){ACT.delete(ci);b.style.background='#fff';b.style.color='';}
      else{ACT.add(ci);b.style.background=GCOLORS[ci];b.style.color='#fff';}render();};
    box.appendChild(b);});
}

function updateCompo(cnt,n){
  const box=document.getElementById('cstats');
  if(SEL===null||n===0){box.innerHTML='';return;}
  const rows=Object.entries(cnt).map(([g,c])=>[+g,c]).sort((a,b)=>b[1]-a[1]).slice(0,12);
  const max=rows.length?rows[0][1]:1;
  let h='<div style="font-weight:600;font-size:11px;color:#555;margin-bottom:3px">genre mix · '
    +n.toLocaleString()+' films (multi-genre, &gt;100%)</div>';
  rows.forEach(([g,c])=>{h+='<div style="display:flex;align-items:center;gap:5px;margin:2px 0">'
    +'<span style="width:66px;text-align:right;font-size:11px">'+GENRES[g]+'</span>'
    +'<span style="flex:1;background:#eee;border-radius:3px"><span style="display:block;height:10px;'
    +'border-radius:3px;background:'+GCOLORS[g]+';width:'+(100*c/max)+'%"></span></span>'
    +'<span style="width:32px;font-size:11px;text-align:right">'+Math.round(100*c/n)+'%</span></div>';});
  const trs=TOPTR[SEL]||[];
  if(trs.length) h+='<div style="margin-top:7px;font-weight:600">Characteristic tropes</div>'
    +'<div style="display:flex;flex-wrap:wrap;gap:3px;margin-top:3px">'
    +trs.map(t=>'<span class="trchip">'+t+'</span>').join('')+'</div>';
  box.innerHTML=h; box.style.display='block';
}

// custom community list of pill buttons (right), replacing the default legend
const cl=document.getElementById('commlist');
cl.innerHTML='<div class="clhdr">Communities · click to isolate</div>'
  +'<div class="clsub">each labelled C# · our community name</div>';
DATA.forEach(t=>{const b=document.createElement('button');b.className='cpill';b.dataset.cid=t.cid;
  b.dataset.color=t.color;
  b.innerHTML='<span class="dot" style="background:'+t.color+'"></span>'
    +'<span class="nm">'+t.name+'</span><span class="sz">'+t.n.toLocaleString()+'</span>';
  b.onclick=()=>{SEL=(SEL===t.cid)?null:t.cid; updatePills(); buildGenres(); render();
    if(SEL!==null && window.__coachStage2) window.__coachStage2();};
  cl.appendChild(b);});
function textOn(hex){const c=hex.replace('#','');
  const r=parseInt(c.substr(0,2),16),g=parseInt(c.substr(2,2),16),bl=parseInt(c.substr(4,2),16);
  return (0.299*r+0.587*g+0.114*bl)>150?'#000':'#fff';}
function fmtN(n){return n>=1e6?(n/1e6)+'M':n>=1e3?(n/1e3)+'k':''+n;}
function updatePills(){document.querySelectorAll('.cpill').forEach(b=>{
  const on=(+b.dataset.cid===SEL); b.classList.toggle('sel',on);
  b.style.background=on?b.dataset.color:'#fff'; b.style.color=on?textOn(b.dataset.color):'';});}

document.getElementById('slider').oninput=e=>{THR=STOPS[+e.target.value];render();};
document.getElementById('clear').onclick=()=>{buildGenres();render();};

const qEl=document.getElementById('q'), qmenu=document.getElementById('qmenu'), qrd=document.getElementById('qrd');
let qmatches=[];
function hideMenu(){qmenu.style.display='none';}
function clearMark(){Plotly.restyle(gd,{x:[[]],y:[[]]},[SIDX]);Plotly.relayout(gd,{annotations:[]});}
function markFilm(m){                                   // m = [name, x, y, hoverHTML]
  if(SEL!==null){SEL=null;updatePills();buildGenres();render();}    // show all points so it's visible
  Plotly.restyle(gd,{x:[[m[1]]],y:[[m[2]]]},[SIDX]);
  Plotly.relayout(gd,{annotations:[{x:m[1],y:m[2],text:m[3],showarrow:true,arrowhead:2,arrowwidth:1.1,
    ax:28,ay:-48,align:'left',bgcolor:'rgba(255,255,255,0.97)',bordercolor:'#888',borderwidth:1,borderpad:5,
    font:{size:11}}],'xaxis.range':[m[1]-4,m[1]+4],'yaxis.range':[m[2]-4,m[2]+4]});
  qrd.textContent='';
}
function showMenu(){
  const q=qEl.value.trim().toLowerCase();
  if(!q){hideMenu();clearMark();qrd.textContent='';return;}
  qmatches=[];
  for(const s of SEARCH){ if(s[0].toLowerCase().includes(q)){qmatches.push(s); if(qmatches.length>=8)break;} }
  if(!qmatches.length){qmenu.innerHTML='<div class="qitem" style="color:#999">no match</div>';qmenu.style.display='block';return;}
  qmenu.innerHTML=qmatches.map((m,i)=>'<div class="qitem'+(i===0?' active':'')+'" data-i="'+i+'">'+m[0]+'</div>').join('');
  qmenu.querySelectorAll('.qitem[data-i]').forEach(it=>it.onclick=()=>{
    const m=qmatches[+it.dataset.i]; qEl.value=m[0]; hideMenu(); markFilm(m);});
  qmenu.style.display='block';
}
qEl.addEventListener('input',showMenu);
qEl.addEventListener('keydown',e=>{
  if(e.key==='Enter'&&qmatches.length){qEl.value=qmatches[0][0];hideMenu();markFilm(qmatches[0]);}
  else if(e.key==='Escape'){hideMenu();}});
document.getElementById('qx').onclick=()=>{qEl.value='';hideMenu();clearMark();qrd.textContent='';};
document.addEventListener('click',e=>{if(!document.getElementById('qwrap').contains(e.target)&&e.target.id!=='qx')hideMenu();});

// ---------------- onboarding coach-marks (self-contained, no libraries) ----------------
(function(){
  const ring=document.getElementById('coachring'), box=document.getElementById('coach');
  let stage2shown=false;   // show the tour on every page load; stage 2 once per load
  function spotlight(id){
    const el=document.getElementById(id); if(!el) return null;
    const r=el.getBoundingClientRect(); if(!r.width) return null;
    ring.style.display='block';
    ring.style.left=(r.left-6)+'px'; ring.style.top=(r.top-6)+'px';
    ring.style.width=(r.width+12)+'px'; ring.style.height=(r.height+12)+'px';
    return r;
  }
  function placeBox(r,side){
    box.style.display='block';
    const bw=box.offsetWidth, bh=box.offsetHeight, m=16; let l,t;
    if(side==='left'){l=r.left-bw-m; t=r.top;}
    else if(side==='below'){l=r.left+r.width/2-bw/2; t=r.top+r.height+m;}
    else if(side==='above'){l=r.left+r.width/2-bw/2; t=r.top-bh-m;}
    else {l=r.right+m; t=r.top;}
    box.style.left=Math.max(8,Math.min(l,innerWidth-bw-8))+'px';
    box.style.top=Math.max(8,Math.min(t,innerHeight-bh-8))+'px';
  }
  function tour(steps,after){
    let i=0;
    function finish(){ring.style.display='none';box.style.display='none'; if(after)after();}
    function show(){
      const s=steps[i], r=spotlight(s.el); if(!r){finish();return;}
      box.innerHTML='<div>'+s.html+'</div><div class="cnav"><span class="cstep">'+(i+1)+' / '+steps.length
        +'</span><span><button class="cskip">skip</button> <button class="cbtn">'
        +(i===steps.length-1?'Got it':'Next')+'</button></span></div>';
      placeBox(r,s.side);
      box.querySelector('.cbtn').onclick=()=>{i++; i<steps.length?show():finish();};
      box.querySelector('.cskip').onclick=finish;
    }
    show();
  }
  function stage1(){
    tour([
      {el:'commlist', side:'left',  html:'<b>Click any community</b> on the right to isolate it on the map.'},
      {el:'qwrap',    side:'below', html:'<b>Search for any film</b> — the map zooms to it and shows its details.'},
      {el:'votesbox', side:'above', html:'<b>Drag the slider</b> to keep only films above a chosen IMDb vote count.'},
    ]); }
  window.__coachStage2=function(){ if(stage2shown) return; stage2shown=true;   // once per page load
    setTimeout(()=>tour([
      {el:'genres', side:'right', html:'<b>Select genres</b> to highlight the films in this community that have them.'},
      {el:'cstats', side:'right', html:'This panel also lists the community\\u2019s <b>characteristic tropes</b> and its genre mix.'},
    ]), 140); };
  setTimeout(stage1, 450);
})();

render();
</script></body></html>"""

import plotly
html = (TEMPLATE
        .replace("__PLOTLYJS__", plotly.offline.get_plotlyjs())
        .replace("__DATA__", json.dumps(traces))
        .replace("__GENRES__", json.dumps(GENRES))
        .replace("__SEARCH__", json.dumps(search))
        .replace("__TOPTROPES__", json.dumps(toptr))
        .replace("__GCOLORS__", json.dumps(GCOLORS))
        .replace("__STOPS__", json.dumps(STOPS))
        .replace("__LAYOUT__", json.dumps(layout))
        .replace("__MAXIDX__", str(len(STOPS) - 1)))

out = DATA / "lg_genre_map.html"
out.write_text(html, encoding="utf-8")
print(f"wrote {out}  ({out.stat().st_size/1e6:.1f} MB, {len(df):,} films, {len(order)} communities)")
