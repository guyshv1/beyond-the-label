"""Audit TV Tropes film -> IMDb metadata matches across the full dataset.

Run from Guy_Recommender/code:
    python audit_imdb_matches.py

The script is read-only with respect to the project data. It writes audit reports to
Guy_Recommender/output/imdb_match_audit/ and never edits films.parquet.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent


# Cases already verified against the official IMDb title pages. These are included as
# regression checks, not as a replacement for fixing the matching pipeline.
KNOWN_EXPECTED = {
    "ANewHope": ("tt0076759", 1977),
    "AttackOfTheClones": ("tt0121765", 2002),
    "ThePhantomMenace": ("tt0120915", 1999),
    "Dune2021": ("tt1160419", 2021),
    "TheForceAwakens": ("tt2488496", 2015),
    "TheRiseOfSkywalker": ("tt2527338", 2019),
}


def clean_text(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def normalized_key(value: object) -> str:
    return re.sub(r"[^a-z0-9]", "", clean_text(value).lower())


def encoded_year(film: object) -> float:
    match = re.search(r"((?:18|19|20)\d{2})$", clean_text(film))
    return float(match.group(1)) if match else np.nan


def require_columns(frame: pd.DataFrame, required: list[str]) -> None:
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise SystemExit(f"films.parquet is missing required columns: {missing}")


def add_reason(reasons: list[list[str]], mask: pd.Series, label: str) -> None:
    positions = np.flatnonzero(mask.fillna(False).to_numpy())
    for position in positions:
        reasons[int(position)].append(label)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--films",
        type=Path,
        default=ROOT / "data" / "films.parquet",
        help="Path to films.parquet",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "output" / "imdb_match_audit",
        help="Directory for audit reports",
    )
    args = parser.parse_args()

    films_path = args.films.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    films = pd.read_parquet(films_path).reset_index(drop=True)
    require_columns(films, ["film", "title", "year", "tconst", "genres", "n_tropes"])

    n_rows = len(films)
    audit = films.copy()

    audit["film_key"] = audit["film"].map(normalized_key)
    audit["title_key"] = audit["title"].map(normalized_key)
    audit["encoded_year"] = audit["film"].map(encoded_year)

    if "slug_year" in audit.columns:
        slug_year = pd.to_numeric(audit["slug_year"], errors="coerce")
        audit["source_year"] = slug_year.fillna(audit["encoded_year"])
    else:
        audit["source_year"] = audit["encoded_year"]

    audit["matched_year"] = pd.to_numeric(audit["year"], errors="coerce")
    audit["year_gap"] = (audit["source_year"] - audit["matched_year"]).abs()
    audit["n_tropes_num"] = pd.to_numeric(audit["n_tropes"], errors="coerce").fillna(0)

    if "votes" in audit.columns:
        audit["votes_num"] = pd.to_numeric(audit["votes"], errors="coerce")
    else:
        audit["votes_num"] = np.nan

    if "match_confident" in audit.columns:
        confident = audit["match_confident"].fillna(False).astype(bool)
    else:
        confident = pd.Series(False, index=audit.index)

    if "match_how" in audit.columns:
        match_how = audit["match_how"].fillna("").astype(str)
    else:
        match_how = pd.Series("", index=audit.index)

    tconst = audit["tconst"].map(clean_text)
    genres = audit["genres"].map(clean_text)
    title = audit["title"].map(clean_text)

    missing_tconst = tconst.eq("")
    invalid_tconst = ~missing_tconst & ~tconst.str.fullmatch(r"tt\d{7,9}")
    missing_year = audit["matched_year"].isna()
    missing_genres = genres.eq("")
    missing_title = title.eq("")
    # Comparisons on pandas nullable integer columns can themselves contain pd.NA.
    # A missing source/matched year is handled separately by ``missing_year`` and
    # must not be converted directly to int while building the suspicion score.
    year_mismatch_any = audit["year_gap"].ge(1).fillna(False).astype(bool)
    year_mismatch_strong = audit["year_gap"].gt(1).fillna(False).astype(bool)

    no_title_match = match_how.eq("no_title_match")
    key_only = match_how.eq("key_only")
    key_popularity = match_how.eq("key_popularity")
    weak_method = no_title_match | key_only | key_popularity

    high_tropes = audit["n_tropes_num"].ge(100)
    very_high_tropes = audit["n_tropes_num"].ge(300)
    low_or_missing_votes = audit["votes_num"].isna() | audit["votes_num"].lt(1_000)
    modest_or_missing_votes = audit["votes_num"].isna() | audit["votes_num"].lt(10_000)
    high_trope_low_votes = high_tropes & low_or_missing_votes
    very_high_trope_low_votes = very_high_tropes & modest_or_missing_votes

    title_counts = audit.loc[audit["title_key"].ne(""), "title_key"].value_counts()
    audit["same_title_rows"] = audit["title_key"].map(title_counts).fillna(0).astype(int)
    ambiguous_title = audit["same_title_rows"].gt(1)
    ambiguous_weak_match = ambiguous_title & weak_method

    # Similarity is diagnostic only. Franchise subtitles often legitimately differ from
    # IMDb primary titles, so a low value does not by itself increase the suspicion score.
    audit["film_title_similarity"] = [
        SequenceMatcher(None, film_key, title_key).ratio()
        if film_key and title_key
        else np.nan
        for film_key, title_key in zip(audit["film_key"], audit["title_key"])
    ]

    score = pd.Series(0, index=audit.index, dtype="int64")
    score += missing_tconst.astype(int) * 4
    score += invalid_tconst.astype(int) * 4
    score += (~confident).astype(int) * 2
    score += no_title_match.astype(int) * 3
    score += key_popularity.astype(int) * 2
    score += key_only.astype(int)
    score += year_mismatch_any.astype(int) * 2
    score += year_mismatch_strong.astype(int) * 3
    score += missing_year.astype(int) * 2
    score += missing_genres.astype(int) * 2
    score += missing_title.astype(int) * 3
    score += high_trope_low_votes.astype(int) * 3
    score += very_high_trope_low_votes.astype(int) * 2
    score += ambiguous_weak_match.astype(int) * 2
    audit["suspicion_score"] = score

    reasons: list[list[str]] = [[] for _ in range(n_rows)]
    add_reason(reasons, missing_tconst, "missing_tconst")
    add_reason(reasons, invalid_tconst, "invalid_tconst")
    add_reason(reasons, ~confident, "not_confident")
    add_reason(reasons, no_title_match, "no_title_match")
    add_reason(reasons, key_popularity, "key_popularity")
    add_reason(reasons, key_only, "key_only")
    add_reason(reasons, year_mismatch_any, "source_vs_matched_year")
    add_reason(reasons, missing_year, "missing_year")
    add_reason(reasons, missing_genres, "missing_genres")
    add_reason(reasons, missing_title, "missing_title")
    add_reason(reasons, high_trope_low_votes, "high_tropes_low_or_missing_votes")
    add_reason(reasons, very_high_trope_low_votes, "very_high_tropes_under_10k_votes")
    add_reason(reasons, ambiguous_weak_match, "ambiguous_title_weak_method")
    audit["audit_reasons"] = [";".join(items) for items in reasons]

    suspicious = audit[audit["suspicion_score"].ge(3)].copy()
    high_impact = audit[
        audit["suspicion_score"].ge(5)
        | (audit["suspicion_score"].ge(3) & high_tropes)
    ].copy()
    unmatched = audit[missing_tconst].copy()
    year_mismatches = audit[year_mismatch_any].copy()
    collisions = audit[ambiguous_title & weak_method].copy()

    duplicate_tconst_mask = ~missing_tconst & tconst.duplicated(keep=False)
    duplicate_tconst = audit[duplicate_tconst_mask].copy()

    known_rows = []
    for film_id, (expected_tconst, expected_year) in KNOWN_EXPECTED.items():
        matches = audit[audit["film"].astype(str).eq(film_id)]
        if matches.empty:
            known_rows.append(
                {
                    "film": film_id,
                    "actual_tconst": "ROW_MISSING",
                    "actual_year": np.nan,
                    "expected_tconst": expected_tconst,
                    "expected_year": expected_year,
                    "correct": False,
                }
            )
            continue
        row = matches.iloc[0]
        actual_tconst = clean_text(row["tconst"])
        actual_year = row["matched_year"]
        known_rows.append(
            {
                "film": film_id,
                "actual_tconst": actual_tconst,
                "actual_year": actual_year,
                "expected_tconst": expected_tconst,
                "expected_year": expected_year,
                "correct": actual_tconst == expected_tconst
                and pd.notna(actual_year)
                and int(actual_year) == expected_year,
            }
        )
    known = pd.DataFrame(known_rows)

    preferred_columns = [
        "film",
        "title",
        "source_year",
        "year",
        "year_gap",
        "tconst",
        "genres",
        "rating",
        "votes",
        "n_tropes",
        "match_how",
        "match_confident",
        "same_title_rows",
        "film_title_similarity",
        "suspicion_score",
        "audit_reasons",
    ]
    report_columns = [column for column in preferred_columns if column in audit.columns]

    def ordered(frame: pd.DataFrame) -> pd.DataFrame:
        if frame.empty:
            return frame.reindex(columns=report_columns)
        return frame.sort_values(
            ["suspicion_score", "n_tropes_num", "votes_num"],
            ascending=[False, False, False],
            na_position="last",
        )[report_columns]

    ordered(suspicious).to_csv(output_dir / "all_suspicious_matches.csv", index=False)
    ordered(high_impact).to_csv(output_dir / "high_impact_matches.csv", index=False)
    ordered(unmatched).to_csv(output_dir / "unmatched_films.csv", index=False)
    ordered(year_mismatches).to_csv(output_dir / "year_mismatches.csv", index=False)
    ordered(collisions).to_csv(output_dir / "ambiguous_title_matches.csv", index=False)
    ordered(duplicate_tconst).to_csv(output_dir / "duplicate_tconst_matches.csv", index=False)
    known.to_csv(output_dir / "known_regression_cases.csv", index=False)

    method_counts = (
        pd.DataFrame({"match_how": match_how, "match_confident": confident})
        .value_counts(dropna=False)
        .rename("count")
        .reset_index()
        .sort_values("count", ascending=False)
    )
    method_counts.to_csv(output_dir / "match_method_counts.csv", index=False)

    total_trope_links = float(audit["n_tropes_num"].sum())
    suspicious_trope_links = float(suspicious["n_tropes_num"].sum())
    high_impact_trope_links = float(high_impact["n_tropes_num"].sum())

    reason_counts = Counter(
        reason
        for row_reasons in reasons
        for reason in row_reasons
    )

    summary = {
        "films_path": str(films_path),
        "total_films": n_rows,
        "matched_tconst": int((~missing_tconst).sum()),
        "missing_tconst": int(missing_tconst.sum()),
        "invalid_tconst": int(invalid_tconst.sum()),
        "not_confident": int((~confident).sum()),
        "suspicious_score_ge_3": int(len(suspicious)),
        "high_impact": int(len(high_impact)),
        "year_mismatch_any": int(year_mismatch_any.sum()),
        "year_mismatch_strong_gt_1": int(year_mismatch_strong.sum()),
        "high_tropes_low_or_missing_votes": int(high_trope_low_votes.sum()),
        "very_high_tropes_under_10k_votes": int(very_high_trope_low_votes.sum()),
        "ambiguous_title_weak_method": int(ambiguous_weak_match.sum()),
        "duplicate_tconst_rows": int(duplicate_tconst_mask.sum()),
        "known_regression_cases_correct": int(known["correct"].sum()),
        "known_regression_cases_total": int(len(known)),
        "total_trope_links_from_n_tropes": int(total_trope_links),
        "suspicious_trope_links": int(suspicious_trope_links),
        "suspicious_trope_link_fraction": (
            suspicious_trope_links / total_trope_links if total_trope_links else 0.0
        ),
        "high_impact_trope_links": int(high_impact_trope_links),
        "high_impact_trope_link_fraction": (
            high_impact_trope_links / total_trope_links if total_trope_links else 0.0
        ),
        "reason_counts": dict(sorted(reason_counts.items())),
    }

    movie_map_path = ROOT / "output" / "movielens_movie_map.parquet"
    if movie_map_path.exists():
        try:
            movie_map = pd.read_parquet(movie_map_path)
            film_column = next(
                (column for column in ["film", "film_id", "movie_film"] if column in movie_map.columns),
                None,
            )
            if film_column:
                suspicious_ids = set(suspicious["film"].astype(str))
                high_impact_ids = set(high_impact["film"].astype(str))
                mapped_films = movie_map[film_column].astype(str)
                summary["movielens_map_rows"] = int(len(movie_map))
                summary["movielens_map_suspicious_rows"] = int(mapped_films.isin(suspicious_ids).sum())
                summary["movielens_map_high_impact_rows"] = int(mapped_films.isin(high_impact_ids).sum())
                movie_map[mapped_films.isin(suspicious_ids)].to_csv(
                    output_dir / "movielens_suspicious_mappings.csv", index=False
                )
        except Exception as error:  # The core films audit should still finish.
            summary["movielens_map_audit_error"] = repr(error)

    (output_dir / "audit_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    lines = [
        "IMDb MATCH AUDIT",
        "================",
        f"Total films: {n_rows:,}",
        f"Matched tconst: {(~missing_tconst).sum():,}",
        f"Missing tconst: {missing_tconst.sum():,}",
        f"Not confident: {(~confident).sum():,}",
        f"Suspicious (score >= 3): {len(suspicious):,}",
        f"High-impact candidates: {len(high_impact):,}",
        f"Year mismatches (>= 1): {year_mismatch_any.sum():,}",
        f"Strong year mismatches (> 1): {year_mismatch_strong.sum():,}",
        f"Duplicate tconst rows: {duplicate_tconst_mask.sum():,}",
        f"Known regression cases correct: {known['correct'].sum():,}/{len(known):,}",
        f"Suspicious share of films: {len(suspicious) / n_rows:.2%}",
        f"Suspicious share of trope links: {summary['suspicious_trope_link_fraction']:.2%}",
        f"High-impact share of trope links: {summary['high_impact_trope_link_fraction']:.2%}",
        "",
        f"Reports written to: {output_dir}",
    ]
    summary_text = "\n".join(lines) + "\n"
    (output_dir / "audit_summary.txt").write_text(summary_text, encoding="utf-8")
    print(summary_text)


if __name__ == "__main__":
    main()
