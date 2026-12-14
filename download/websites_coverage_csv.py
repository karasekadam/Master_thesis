import csv
import json
import re
from datetime import date

import requests

from download.newsmatics_api import base_url, create_session, get_json


def normalize_name(name: str) -> str:
    name = name.lower()
    name = re.sub(r'^the\s+', "", name)
    return re.sub(r'[^a-z0-9]', "", name)


def get_publications(session: requests.Session, query: str) -> list[dict]:
    publications = []
    offset = 0
    while True:
        data = get_json(session, base_url + "/publications",
                   {"filter[query]": query, "page[size]": 50, "page[offset]": offset})
        publications += data["publications"]
        offset += len(data["publications"])
        if not data["publications"] or offset >= data["pagination"]["total"]:
            return publications


def publication_by_url(session: requests.Session, domain: str) -> dict | None:
    try:
        return get_json(session, base_url + "/publications/by-url", {"url": "https://" + domain})["publication"]
    except requests.HTTPError as e:
        if e.response.status_code == 404:
            return None
        raise


# finds all publications of a site, returns them and how they were found
def resolve(session: requests.Session, name: str, domains: list[str]) -> tuple:
    seeds = []
    if domains:
        method = "domain"
        for domain in domains:
            publication = publication_by_url(session, domain)
            if publication:
                seeds.append(publication)
    else:
        # searches also with punctuation stripped: "Yahoo! News" finds nothing, "Yahoo News" does
        method = "exact name"
        candidates = get_publications(session, name)
        if not candidates:
            candidates = get_publications(session, re.sub(r'[^\w\s]', "", name))
        seeds = [p for p in candidates if normalize_name(p["name"]) == normalize_name(name)]

        if not seeds:
            method = "guessed domain"
            guess = normalize_name(name)
            for domain in [f"www.{guess}.com", f"{guess}.com"]:
                publication = publication_by_url(session, domain)
                if publication:
                    seeds.append(publication)
                    break

    # adds sibling publications listed under the same name, outlets are often split across several ids
    found = {p["id"]: p for p in seeds}
    for seed_name in {p["name"] for p in seeds}:
        for p in get_publications(session, seed_name):
            if p["name"] == seed_name:
                found.setdefault(p["id"], p)
    return list(found.values()), method


# monthly article counts, the api allows at most a year per request
def monthly_counts(session: requests.Session, publication_id: int, start: date, end: date) -> dict[str, int]:
    counts = {}
    for year in range(start.year, end.year + 1):
        data = get_json(session, base_url + "/articles/counts", {
            "group-by": "month",
            "filter[publication-id]": publication_id,
            "filter[start-date]": max(start, date(year, 1, 1)).isoformat(),
            "filter[end-date]": min(end, date(year, 12, 31)).isoformat(),
        })
        counts.update(data["counts"])
    return counts


def by_year(monthly: dict[str, int]) -> dict[str, int]:
    yearly = {}
    for month, count in monthly.items():
        yearly[month[:4]] = yearly.get(month[:4], 0) + count
    return yearly


# yearly article availability of every website in all_websites of sources.json, one csv row per website
def main(sources_file: str, output_file: str, start_date: str, end_date: str) -> None:
    start = date.fromisoformat(start_date)
    end = date.fromisoformat(end_date)
    years = [str(y) for y in range(start.year, end.year + 1)]
    session = create_session()

    with open(sources_file, encoding="utf-8") as f:
        websites = json.load(f)["all_websites"]

    rows = []
    for site in websites:
        publications, _ = resolve(session, site["name"], [site["domain"], *site.get("alt_domains", [])])

        # sums the monthly counts of all publications of the site
        monthly = {}
        for p in publications:
            for month, count in monthly_counts(session, p["id"], start, end).items():
                monthly[month] = monthly.get(month, 0) + count
        yearly = by_year(monthly)
        active = sorted(m for m, c in monthly.items() if c)

        row = {
            "name": site["name"],
            "domain": site["domain"],
            "publication_ids": ";".join(str(p["id"]) for p in publications),
            "publication_domains": ";".join(p["domain"] for p in publications),
            "first_month": active[0] if active else "",
            "last_month": active[-1] if active else "",
            "months_with_articles": len(active),
            "total": sum(yearly.values()),
        }
        for year in years:
            row[year] = yearly.get(year, 0)
        rows.append(row)
        print(f"{site['name']}: {len(publications)} publication(s), {row['total']} articles")

    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} websites to {output_file}")


if __name__ == "__main__":
    SOURCES_FILE = "sources.json"
    OUTPUT_FILE = "data/websites_coverage.csv"
    START_DATE = "2010-01-01"
    END_DATE = "2026-10-01"

    main(SOURCES_FILE, OUTPUT_FILE, START_DATE, END_DATE)
