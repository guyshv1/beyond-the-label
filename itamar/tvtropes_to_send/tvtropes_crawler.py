"""
TVTropes Crawler
Usage: python tvtropes_crawler.py

Step 1: Run with --test to verify extraction works
Step 2: Run with --crawl to crawl films

Requirements:
    pip install curl-cffi beautifulsoup4 playwright
    playwright install chromium
"""

import argparse
import json
import time
import re
from pathlib import Path
from bs4 import BeautifulSoup
from curl_cffi import requests as cf_requests

# Alongside this script, where movie_tropes.json already lives.
OUTPUT_DIR = Path(__file__).resolve().parent

BASE_URL = "https://tvtropes.org"

# Animated features live under WesternAnimation/, not Film/. Animation/ and
# Anime/ hold the rest of the films the film indexes link to.
NAMESPACES = ("Film", "WesternAnimation", "Animation", "Anime")

# Navigation/meta trope categories to filter out
META_TROPES = {
    "Tropes", "Media", "Film", "Literature", "Anime", "Main", "FAQ",
    "Administrivia", "ActionAdventureTropes", "ComedyTropes", "DramaTropes",
    "HorrorTropes", "LoveTropes", "SpeculativeFictionTropes",
    "CrimeAndPunishmentTropes", "CommercialsTropes", "NewsTropes",
    "WarTropes", "SportsStoryTropes", "AnimationTropes", "ComicBookTropes",
    "GameTropes", "PrintMediaTropes", "TabletopGames", "TheaterTropes",
    "VisualNovel", "Webcomics", "Theater", "ProfessionalWrestling",
    "NewMediaTropes", "FanFic", "Radio", "SequentialArt",
    "MusicAndSoundEffects", "WikiTropes", "UniversalTropes",
    "AppliedPhlebotinum", "CharacterizationTropes", "Characters",
    "CharactersAsDevice", "Dialogue", "Motifs", "NarrativeDevices",
    "Paratext", "Plots", "Settings", "Spectacle", "BritishTellyTropes",
    "TheContributors", "CreatorSpeak", "Creators", "DerivativeWorks",
    "LanguageTropes", "LawsAndFormulas", "ShowBusiness",
    "SplitPersonalityTropes", "StockRoom", "TropeTropes", "TruthAndLies",
    "TruthInTelevision", "BetrayalTropes", "CensorshipTropes",
    "VideogameTropes", "SchoolTropes", "FoodTropes",
    "FateAndProphecyTropes", "MoralityTropes", "CombatTropes",
    "FamilyTropes", "HolidayTropes", "PoliticsTropes", "ReligionTropes",
    "MoneyTropes", "MemoryTropes", "DeathTropes", "TropeEntryTemplate",
    "ProgramEntryTemplate", "OmnipresentTropes",
    "CanonicalListOfSubtleTropeDistinctions", "PetPeeveTrope",
    "FilmGenres", "FilmTropes", "FilmSeries", "FilmNoirIndex",
}


def fetch_page(url, retries=4, require_complete=True):
    """Fetch a page using curl_cffi (bypasses Cloudflare). None if it failed."""
    for attempt in range(retries):
        try:
            resp = cf_requests.get(url, impersonate="chrome", timeout=30)
            if resp.status_code == 200:
                if not require_complete or is_complete_page(resp.text):
                    return resp.text
                last = "incomplete page (rate limited?)"
            elif resp.status_code == 404:
                return None                    # page does not exist; do not retry
            else:
                last = f"HTTP {resp.status_code}"
        except Exception as e:
            last = f"{type(e).__name__}: {e}"
        if attempt < retries - 1:
            time.sleep(5 * (attempt + 1))      # back off
    print(f"  Failed to fetch {url}: {last}")
    return None


def is_complete_page(html):
    """True if the article body arrived at all."""
    if not html:
        return False
    soup = BeautifulSoup(html, "html.parser")
    article = soup.find("div", id="main-article")
    return article is not None and "/pmwiki/pmwiki.php/" in str(article)


def extract_tropes_from_html(html):
    """Extract Main/ trope links from the article body only."""
    soup = BeautifulSoup(html, "html.parser")
    article = soup.find("div", id="main-article")
    search_html = str(article) if article else html

    tropes = re.findall(r'/pmwiki/pmwiki\.php/Main/([A-Za-z0-9]+)', search_html)
    unique = list(dict.fromkeys(tropes))
    return [t for t in unique if t not in META_TROPES]


def extract_subpage_links(html, film_id):
    """Find this film's trope sub-pages. Naming varies: TropesAToF, Tropes, ..."""
    soup = BeautifulSoup(html, "html.parser")
    article = soup.find("div", id="main-article")
    search_html = str(article) if article else html

    subpages = re.findall(
        r'/pmwiki/pmwiki\.php/(' + re.escape(film_id) + r'/[A-Za-z0-9]*Tropes[A-Za-z0-9]*)',
        search_html,
    )
    return list(dict.fromkeys(subpages))


def get_film_tropes(film_id, namespace="Film"):
    """Tropes for a film, following sub-pages. None if the page never loaded,
    so a network failure is never recorded as a genuinely trope-less film."""
    url = f"{BASE_URL}/pmwiki/pmwiki.php/{namespace}/{film_id}"
    html = fetch_page(url)
    if not html:
        return None

    # The main page lists tropes too, so keep them as well as the sub-pages'.
    all_tropes = extract_tropes_from_html(html)

    for subpage in extract_subpage_links(html, film_id):
        sub_html = fetch_page(f"{BASE_URL}/pmwiki/pmwiki.php/{subpage}")
        if sub_html:
            all_tropes.extend(extract_tropes_from_html(sub_html))
        time.sleep(1)

    return list(dict.fromkeys(all_tropes))


def get_film_index():
    """Get (namespace, film_id) pairs by crawling the film indexes."""
    # TVTropes organizes films by decade — the Franchises and year-range
    # pages contain the actual links
    index_pages = [
        "FilmsOfThe1920s",
        "FilmsOfThe1930s",
        "FilmsOfThe1940s",
        "FilmsOfThe1950s",
        "FilmsOfThe1960s",
        "FilmsOfThe1970s",
        "FilmsOfThe1980s", "FilmsOfThe1980sFranchises",
        "FilmsOf19801984", "FilmsOf19851989",
        "FilmsOfThe1990s", "FilmsOfThe1990sFranchises",
        "FilmsOf19901994", "FilmsOf19951999",
        "FilmsOfThe2000s", "FilmsOfThe2000sFranchises",
        "FilmsOf20002004", "FilmsOf20052009",
        "FilmsOfThe2010s", "FilmsOfThe2010sFranchises",
        "FilmsOf20102014", "FilmsOf20152019",
        "FilmsOfThe2020s", "FilmsOfThe2020sFranchises",
        "AnimatedFilms", "AllCGICartoon", "DisneyAnimatedCanon",
    ]

    all_films = set()
    pattern = re.compile(
        r'/pmwiki/pmwiki\.php/(' + "|".join(NAMESPACES) + r')/([A-Za-z0-9]+)')

    for page_name in index_pages:
        url = f"{BASE_URL}/pmwiki/pmwiki.php/Main/{page_name}"
        html = fetch_page(url)
        if html:
            before = len(all_films)
            all_films.update(pattern.findall(html))
            added = len(all_films) - before
            if added > 0:
                print(f"  {page_name}: +{added} films")
        time.sleep(1)

    return sorted(all_films)


def test_mode():
    """Test extraction on a known movie."""
    print("=" * 60)
    print("TEST MODE")
    print("=" * 60)

    for label, film_id, namespace in [
        ("The Matrix", "TheMatrix1999", "Film"),
        ("Gone with the Wind (was 4 tropes)", "GoneWithTheWind", "Film"),
        ("Shrek (WesternAnimation)", "Shrek", "WesternAnimation"),
    ]:
        print(f"\n--- {label} ---")
        tropes = get_film_tropes(film_id, namespace)
        if tropes is None:
            print("  FETCH FAILED")
            continue
        print(f"Found {len(tropes)} tropes")
        for t in tropes[:10]:
            print(f"  {t}")
        if len(tropes) > 10:
            print(f"  ... and {len(tropes) - 10} more")

    # Check film index
    print("\n--- Film Index (sample) ---")
    url = f"{BASE_URL}/pmwiki/pmwiki.php/Main/FilmsOfThe1990s"
    html = fetch_page(url)
    if html:
        films = re.findall(r'/pmwiki/pmwiki\.php/Film/([A-Za-z0-9]+)', html)
        films = list(dict.fromkeys(films))
        print(f"Films from 1990s index: {len(films)}")
        for f in films[:15]:
            print(f"  {f}")

    print("\n" + "=" * 60)
    print("TEST COMPLETE")
    print("=" * 60)


def crawl_mode(max_films=None, delay=2, refresh_below=0):
    """Crawl film pages and extract tropes.

    refresh_below re-crawls films already stored with fewer than that many
    tropes, which is how the earlier extraction bugs get repaired.
    """
    print("=" * 60)
    print("CRAWL MODE")
    print("=" * 60)

    results_file = OUTPUT_DIR / "movie_tropes.json"

    # Load existing progress
    if results_file.exists():
        with open(results_file, "r") as f:
            results = json.load(f)
        print(f"Loaded {len(results)} existing results")
    else:
        results = {}

    # Get film list
    print("\nBuilding film index...")
    all_films = get_film_index()
    print(f"Total unique films found: {len(all_films)}")

    if max_films:
        all_films = all_films[:max_films]
        print(f"Limiting to {max_films} films")

    # Baseline counts, used to catch stripped responses.
    previous = dict(results)

    stale = {f for f, t in results.items() if len(t) < refresh_below}
    if refresh_below:
        print(f"Re-crawling {len(stale)} films stored with <{refresh_below} tropes")

    # Crawl each film
    failed, suspect = [], []
    for i, (namespace, film_id) in enumerate(all_films):
        if film_id in results and film_id not in stale:
            continue

        print(f"[{i+1}/{len(all_films)}] {film_id}...", end=" ", flush=True)

        try:
            tropes = get_film_tropes(film_id, namespace)
        except Exception as e:
            print(f"ERROR: {e}")
            tropes = None

        # Under load the site serves a stripped article with HTTP 200, which
        # looks like a film that lost most of its tropes. Never accept a drop
        # without confirming it on a second, slower fetch.
        known = len(previous.get(film_id, []))
        if tropes is not None and len(tropes) < known:
            time.sleep(15)
            confirm = get_film_tropes(film_id, namespace)
            if confirm is None or len(confirm) < known:
                suspect.append(film_id)
                print(f"SUSPECT drop {known}->{len(tropes)}, keeping {known}")
                results[film_id] = previous[film_id]
                time.sleep(delay)
                continue
            tropes = confirm

        # Leave failures out entirely so a re-run retries them.
        if tropes is None:
            failed.append(film_id)
            print("FETCH FAILED (will retry on next run)")
        else:
            results[film_id] = tropes
            print(f"{len(tropes)} tropes")

        # Save every 20 films
        if (i + 1) % 20 == 0:
            with open(results_file, "w") as f:
                json.dump(results, f, indent=2)
            print(f"  [Saved progress: {len(results)} films]")

        time.sleep(delay)

    # Final save
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)

    # Summary
    total = sum(len(t) for t in results.values())
    all_trope_ids = set()
    for t in results.values():
        all_trope_ids.update(t)

    print(f"\nDone! {len(results)} films crawled")
    print(f"Total trope occurrences: {total}")
    print(f"Unique tropes: {len(all_trope_ids)}")
    print(f"Zero-trope pages: {sum(1 for t in results.values() if not t)}")
    if failed:
        print(f"Fetch failures (not saved, re-run to retry): {len(failed)}")
    if suspect:
        print(f"Suspect drops (kept previous tropes): {len(suspect)}")
    print(f"Saved to {results_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TVTropes Film Crawler")
    parser.add_argument("--test", action="store_true", help="Test on a few pages")
    parser.add_argument("--crawl", action="store_true", help="Crawl all films")
    parser.add_argument("--max", type=int, default=None, help="Max films to crawl")
    parser.add_argument("--delay", type=float, default=2, help="Seconds between requests")
    parser.add_argument("--refresh-below", type=int, default=0,
                        help="Re-crawl stored films having fewer than N tropes")
    args = parser.parse_args()

    if args.test:
        test_mode()
    elif args.crawl:
        crawl_mode(max_films=args.max, delay=args.delay,
                   refresh_below=args.refresh_below)
    else:
        print("Usage:")
        print("  python tvtropes_crawler.py --test           # Test a few pages")
        print("  python tvtropes_crawler.py --crawl          # Crawl all films")
        print("  python tvtropes_crawler.py --crawl --max 50 # Crawl first 50")
