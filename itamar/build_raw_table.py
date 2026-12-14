"""Stage 1: scrape -> raw film table with IMDb metadata.

Reads  tvtropes_to_send/movie_tropes.json
Writes data/films_raw.parquet   one row per page, nothing dropped
       data/edges_raw.parquet   one row per (page, trope) pair

The IMDb join lives here because tconst is the only stable film key, and dedup, the
year checks and the bias study all need it. Nothing is excluded: pages that will fail
a filter carry a drop_reason instead.

Needs the IMDb dump: kagglehub.dataset_download("ashirwadsangwan/imdb-dataset").
~4 min, mostly the title.akas pass.
"""

import json
import re
import unicodedata
from itertools import product
from pathlib import Path

import pandas as pd

IMDB = Path.home() / ".cache/kagglehub/datasets/ashirwadsangwan/imdb-dataset/versions/896"
SCRAPE = Path("tvtropes_to_send/movie_tropes.json")
OUT = Path("data")

FILM_TYPES = {"movie": 0, "tvMovie": 1, "video": 2, "short": 3, "tvSpecial": 4}
# Only a feature counts as evidence that a name belongs to a film. Shorts and fan videos
# share names with famous films ("A New Hope") and must never outrank one.
STRONG_TYPES = {"movie", "tvMovie"}
SERIES_TYPES = {"tvSeries", "tvMiniSeries"}
MIN_TROPES = 5

# Franchise pages list the union of several films' tropes.
NOT_A_FILM = (r"(?:FilmSeries|Trilogy|Quadrilogy|Series$|Saga$|Franchise|Anthology"
              r"|OneShots|Collection$|Compilation|KamenRider|Sentai|Precure|Gundam"
              r"|TVSeries|Miniseries|WebVideo|WebSeries|Concert)")

W = ["", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
     "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
     "eighteen", "nineteen", "twenty", "thirty", "forty", "fifty", "sixty", "seventy",
     "eighty", "ninety"]


def small(n):
    return W[n] if n < 20 else W[18 + n // 10] + W[n % 10]


def spellings(digits):
    """300 -> threehundred, 1917 -> nineteenseventeen. Slugs spell numbers out."""
    n, out = int(digits), set()
    if n < 100:
        out.add(small(n))
    elif n < 1000:
        out.add(W[n // 100] + "hundred" + small(n % 100))
    elif n < 10000:
        out.add(small(n // 1000) + "thousand" +
                (W[n // 100 % 10] + "hundred" if n // 100 % 10 else "") + small(n % 100))
    if 1100 <= n <= 2099:
        out.add(small(n // 100) + (small(n % 100) or "hundred"))
    return out - {""}


def norm(s):
    """Comparison key. NFKD folds accents rather than dropping them, so Misérables
    stays reachable."""
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKD", str(s).lower()))


def title_keys(title):
    """An IMDb title as written, plus its digits spelled out."""
    base = norm(title)
    runs = re.findall(r"\d+", base)
    out = {base} if base else set()
    if 1 <= len(runs) <= 2:  # beyond two it is combinatorial for no gain
        for combo in product(*map(spellings, runs)):
            s, at = base, 0
            for run, word in zip(runs, combo):
                i = s.index(run, at)
                s, at = s[:i] + word + s[i + len(run):], i + len(word)
            out.add(s)
    return tuple(out)


def canon_trope(t):
    """ShoutOut, Shoutout -> shoutout."""
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKD", t.lower()))


# ---------------------------------------------------------------- 1. the scrape

pages = json.loads(SCRAPE.read_text())
df = pd.DataFrame({"film": list(pages), "tropes": [list(dict.fromkeys(v)) for v in pages.values()]})
df = df.sort_values("film").reset_index(drop=True)
df["n_tropes"] = df["tropes"].map(len)
print(f"scraped pages          : {len(df):,}  edges {df['n_tropes'].sum():,}")
print(f"  zero-trope pages     : {(df['n_tropes'] == 0).sum():,} (kept, flagged)")

# The vocabulary depends on comma-splitting being lossless, so check it.
bad = {t for ts in df["tropes"] for t in ts if not t.isalnum()}
assert not bad, f"non-alphanumeric trope names: {sorted(bad)[:5]}"

# ------------------------------------------------------------- 2. keys and years

df["key"] = df["film"].map(norm)
# A trailing year is TVTropes' disambiguator (TheRaid1954), not part of the title.
df["slug_year"] = pd.to_numeric(
    df["film"].str.extract(r"((?:18|19|20)\d{2})$")[0], errors="coerce")
df["key2"] = df["film"].str.replace(r"((?:18|19|20)\d{2})$", "", regex=True).map(norm)
# TVTropes numbers the first film of a franchise (Shrek1, Jaws1) even though IMDb
# calls it just "Shrek". Without this the first film is the one that loses metadata
# while every sequel matches.
df["key3"] = df["film"].str.replace(r"(?<=[A-Za-z])[1-9]$", "", regex=True).map(norm)
wanted = set(df["key"]) | set(df["key2"]) | set(df["key3"])
print(f"distinct match keys    : {len(wanted):,}")

# ------------------------------------------------------------ 3. IMDb candidates

titles, meta = [], []
series_names, film_names = set(), set()
cols = ["tconst", "titleType", "primaryTitle", "originalTitle", "startYear"]
for ch in pd.read_csv(IMDB / "title.basics.tsv", sep="\t", usecols=cols, dtype=str,
                      quoting=3, na_filter=False, chunksize=1_000_000):
    # Names of our pages only, kept so a page can later be recognised as a series.
    # Features only for film_names: a 2006 short called "Phineas and Ferb" is not
    # evidence that the Phineas and Ferb page is about a film.
    for col in ("primaryTitle", "originalTitle"):
        for names, types in ((series_names, SERIES_TYPES), (film_names, STRONG_TYPES)):
            k = ch.loc[ch["titleType"].isin(types), col].map(norm)
            names.update(k[k.isin(wanted)])

    ch = ch[ch["titleType"].isin(FILM_TYPES)]
    meta.append(ch[["tconst", "titleType", "startYear"]])
    for col in ("primaryTitle", "originalTitle"):
        e = pd.DataFrame({"tconst": ch["tconst"], "key": ch[col].map(title_keys)}).explode("key")
        titles.append(e[e["key"].isin(wanted)])
meta = pd.concat(meta).drop_duplicates("tconst")
titles = pd.concat(titles).drop_duplicates()

# Alternate titles catch re-releases: Communion is IMDb's "Alice, Sweet Alice".
akas = []
for ch in pd.read_csv(IMDB / "title.akas.tsv", sep="\t", usecols=["titleId", "title"],
                      dtype=str, quoting=3, na_filter=False, chunksize=2_000_000):
    ch["key"] = ch["title"].map(norm)
    akas.append(ch.loc[ch["key"].isin(wanted), ["titleId", "key"]])
akas = pd.concat(akas).rename(columns={"titleId": "tconst"}).drop_duplicates()

votes = pd.read_csv(IMDB / "title.ratings.tsv", sep="\t", dtype=str, quoting=3, na_filter=False)
votes["numVotes"] = pd.to_numeric(votes["numVotes"], errors="coerce")
votes["averageRating"] = pd.to_numeric(votes["averageRating"], errors="coerce")

pool = pd.concat([titles.assign(src=0), akas.assign(src=1)])   # 0 primary title, 1 aka
# Found in both sources = a primary-title match, not an alternate one.
pool = pool.sort_values("src").drop_duplicates(["tconst", "key"])
pool = pool.merge(meta, on="tconst").merge(votes, on="tconst", how="left")
pool["numVotes"] = pool["numVotes"].fillna(0)
pool["startYear"] = pd.to_numeric(pool["startYear"], errors="coerce")
pool["rank"] = pool["titleType"].map(FILM_TYPES)
pool["strong"] = pool["titleType"].isin(STRONG_TYPES)
pool["known"] = pool["numVotes"] > 0     # a film with no rating at all is a stub
print(f"candidate pairs        : {len(pool):,} over {pool['tconst'].nunique():,} titles")

# ------------------------------------------------------------------ 4. the join

# TVTropes names a page after the subtitle (ANewHope) while IMDb files the film under its
# full name ("Star Wars: Episode IV - A New Hope"), so the only *exact* title matches are
# fan videos and shorts of that name and the real film is reachable only by its alternate
# titles. Prefer a feature over a short, then the better-known film. Ranking an exact
# title above votes was tried and measured worse: it sent Gladiator to "Gladiator Cop".
ORDER = ["strong", "numVotes", "rank", "src"]
ASC = [False, False, True, True]


def pick(c, year):
    """Choose among IMDb titles sharing a key. Returns (row, how, confident).

    `year` only ever comes from the slug, never from an IMDb column, so a bad match
    cannot confirm itself.
    """
    if pd.notna(year):
        near = c[(c["startYear"] - year).abs() <= 1]
        if len(near):
            best = near.sort_values(ORDER, ascending=ASC).iloc[0]
            return best, "year", True
        # Slug says one year and every candidate says another: a conflict, not a tie.
        if len(c) > 1:
            return None, "year_conflict", False
        return c.iloc[0], "year_conflict_only_option", False

    c = c.sort_values(ORDER, ascending=ASC)
    top = c.iloc[0]
    how = ("primary" if top["src"] == 0 else "aka") + ("" if top["strong"] else "_weak")

    # Nothing here is a plausible film -- only shorts and fan videos IMDb has no ratings
    # for. Leave it unmatched rather than stamp the page with another film's metadata:
    # this is what sent HomeAlone (a duplicate page whose film HomeAlone1 already holds)
    # to a 2023 film called "Odna doma".
    if not top["strong"] and not top["known"]:
        return None, "only_weak_candidates", False

    if len(c) == 1:
        return top, how + "_only", bool(top["strong"] and top["known"])

    peers = c.iloc[1:]
    peers = peers[peers["strong"] == top["strong"]]
    clear = not len(peers) or peers["numVotes"].iloc[0] < 0.10 * top["numVotes"]
    return top, how, bool(top["strong"] and top["known"] and clear)


# Primary and alternate titles share one pool. Consulting akas only as a fallback let a
# junk primary-title match block the only route to the real film.
bykey = {k: g for k, g in pool.groupby("key", sort=False)}


def candidates(r):
    """All IMDb films any spelling of this page's name can reach.

    Taking only the first key that hit meant a page whose raw slug matched something
    junk never saw its real film: Gladiator2000 lost "Gladiator" to another page.
    """
    hits = [bykey[k] for k in {r.key, r.key2, r.key3} if k in bykey]
    if not hits:
        return None
    return hits[0] if len(hits) == 1 else pd.concat(hits).drop_duplicates("tconst")


# Assignment order is evidence. Dated pages go first and each film is reserved once
# taken, so Cinderella1947 constrains a bare Cinderella instead of the two fighting
# over one id. Within a tier the better-documented page wins.
tier = []
for r in df.itertuples(index=False):
    c = candidates(r)
    if c is None:
        tier.append(3)
    elif pd.notna(r.slug_year):
        tier.append(0)
    elif len(c) == 1:
        tier.append(1)
    else:
        tier.append(2)
df["tier"] = tier

taken, rows = set(), {}
for i in df.sort_values(["tier", "n_tropes"], ascending=[True, False]).index:
    r = df.loc[i]
    c = candidates(r)
    if c is None:
        rows[i] = ("", "no_title_match", False)
        continue
    free = c[~c["tconst"].isin(taken)]
    if not len(free):
        rows[i] = ("", "tconst_taken", False)
        continue
    best, how, ok = pick(free, r["slug_year"])
    if best is None:
        rows[i] = ("", how, False)
        continue
    taken.add(best["tconst"])
    rows[i] = (best["tconst"], how, ok)

df[["tconst", "match_how", "match_confident"]] = pd.DataFrame.from_dict(
    rows, orient="index", columns=["tconst", "match_how", "match_confident"]).reindex(df.index)
hit = df["tconst"] != ""
print(f"matched to IMDb        : {hit.sum():,}/{len(df):,} ({100 * hit.mean():.1f}%)")
print("  assignment tier      : " + ", ".join(
    f"{n} {lbl}" for lbl, n in zip(["year", "unambiguous", "popularity", "no-title"],
                                   df["tier"].value_counts().sort_index())))
# Two pages sharing one film's metadata is exactly what the old join got wrong.
assert not df.loc[hit, "tconst"].duplicated().any(), "a tconst is claimed twice"

# ----------------------------------------------------------- 5. attach metadata

want = set(df.loc[hit, "tconst"])
cols = ["tconst", "primaryTitle", "startYear", "genres"]
basics = pd.concat([c[c["tconst"].isin(want)] for c in
                    pd.read_csv(IMDB / "title.basics.tsv", sep="\t", usecols=cols, dtype=str,
                                quoting=3, na_filter=False, chunksize=1_000_000)])
m = df.merge(basics.merge(votes, on="tconst", how="left"), on="tconst", how="left")

raw = pd.DataFrame({
    "film": df["film"],
    "tconst": df["tconst"],
    "title": m["primaryTitle"].fillna(""),
    "year": pd.to_numeric(m["startYear"], errors="coerce").astype("Int64"),
    "rating": pd.to_numeric(m["averageRating"], errors="coerce"),
    "votes": pd.to_numeric(m["numVotes"], errors="coerce").astype("Int64"),
    "genres": m["genres"].fillna("").replace(r"\N", "", regex=False),  # \N means missing
    "n_tropes": df["n_tropes"],
    "slug_year": df["slug_year"].astype("Int64"),
    "match_how": df["match_how"],
    "match_confident": df["match_confident"],
})

# Independent check: where a page states its own year, does IMDb agree?
both = raw["slug_year"].notna() & raw["year"].notna()
agree = (raw.loc[both, "slug_year"] - raw.loc[both, "year"]).abs() <= 1
print(f"slug-year agreement    : {agree.sum():,}/{both.sum():,} ({100 * agree.mean():.1f}%)")

# ------------------------------------------------------------------ 6. duplicates

# Page names are JSON keys, so exact duplicate rows are impossible. What happens is
# two differently-named pages carrying the same trope set.
sig = raw["n_tropes"].astype(str) + "|" + df["tropes"].map(lambda ts: ",".join(sorted(ts)))
raw["dup_trope_set"] = sig.duplicated(keep=False) & (raw["n_tropes"] > 0)
print(f"identical trope sets   : {sig[raw['dup_trope_set']].nunique():,} groups over "
      f"{raw['dup_trope_set'].sum():,} pages")

# Fallback key for films with no tconst.
ty = raw["title"].map(norm) + "|" + raw["year"].astype(str)
raw["dup_title_year"] = (raw["title"] != "") & ty.duplicated(keep=False)

# ------------------------------------------------------------------ 7. exclusions

# Recorded, not applied: preprocess.py enforces them, and keeping the reason here is
# what lets the bias study compare kept against dropped.
raw["drop_reason"] = ""
raw.loc[raw["n_tropes"] < MIN_TROPES, "drop_reason"] = f"under_{MIN_TROPES}_tropes"
raw.loc[raw["n_tropes"] == 0, "drop_reason"] = "zero_tropes"
raw.loc[raw["film"].str.contains(NOT_A_FILM), "drop_reason"] = "not_a_film"

# The Animation/ and Anime/ indexes link to ongoing series as well as films. A page named
# after a TV series, after no feature, that also matched no film, is a series.
# Name-based and so not exhaustive: a fan miniseries is titled "Revenge of the Sith"
# while the film is "Star Wars: Episode III - ...", so tightening this past the name
# deletes real films. Kept simple; the residue is listed as a limitation.
looks_series = (raw["film"].str.replace(r"((?:18|19|20)\d{2})$", "", regex=True).map(norm)
                .isin(series_names - film_names))
raw.loc[looks_series & (raw["tconst"] == ""), "drop_reason"] = "tv_series"

raw["kept"] = raw["drop_reason"] == ""

edges = pd.DataFrame({
    "film": df["film"].repeat(df["n_tropes"]).to_numpy(),
    "trope_raw": [t for ts in df["tropes"] for t in ts],
})
edges["trope"] = edges["trope_raw"].map(canon_trope)

OUT.mkdir(exist_ok=True)
raw.to_parquet(OUT / "films_raw.parquet", index=False)
edges.to_parquet(OUT / "edges_raw.parquet", index=False)

print(f"\nraw table              : {len(raw):,} pages, {len(edges):,} edges")
print(f"  would be kept        : {raw['kept'].sum():,}")
print(raw.loc[~raw["kept"], "drop_reason"].value_counts().to_string())
print(f"IMDb coverage          : {100 * hit.mean():.1f}%")
print(f"  low-confidence       : {(~raw['match_confident'] & hit).sum():,}")

# Pages whose title collides with something else, which is what the ordering above is
# for. Checked every run so a regression cannot quietly reach the report.
# Franchise entries IMDb files under a longer name, which is the collision the ordering
# above exists for. HomeAlone/TheHangover are deliberately absent: those are duplicate
# pages whose film is correctly held by HomeAlone1 and TheHangover2009.
CONTROL = {"ANewHope": 1977, "TheEmpireStrikesBack": 1980, "ReturnOfTheJedi": 1983,
           "ThePhantomMenace": 1999, "AttackOfTheClones": 2002, "RevengeOfTheSith": 2005,
           "MasterAndCommander": 2003, "Gladiator2000": 2000, "HomeAlone1": 1990,
           "TheHangover2009": 2009, "DrStrangelove": 1964}
print("\ncontrol cases:")
for name, want_year in CONTROL.items():
    r = raw[raw["film"] == name]
    if not len(r):
        print(f"  --  {name:22s} not crawled")
        continue
    got = r.iloc[0]["year"]
    ok = pd.notna(got) and abs(int(got) - want_year) <= 1
    print(f"  {'OK ' if ok else 'BAD'} {name:22s} {want_year} -> "
          f"{r.iloc[0]['title'] or '(unmatched)'} ({got})")
