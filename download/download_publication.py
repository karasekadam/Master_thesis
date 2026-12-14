import calendar
import json
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import requests

from common.news_data import write_jsonl
from download.newsmatics_api import base_url, create_session

cnn_publications = [5, 49991]
yahoo_publications = [400, 66755]
fox_news = [98, 81355]
nytimes = [36, 57151]
nbc = [57725, 61649]
washington_post = [1, 14572]
msn = [24313]
abc = [4979, 86781]
huffpost = [52292, 57166]
bbc_news = [52291, 52298]
usa_today = [102]
buzzfeed_news = [63258]
npr_news = [6926, 71606]
wsj = [2690, 59486]
cbs = [66735]
new_york_post = [50871]

request_window = 24 * 3600  # the request budget is counted over a rolling 24 hours


# saves the state through a temporary file so that an interrupted write cannot corrupt it
def save_state(state: dict, state_file: Path) -> None:
    tmp = state_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1))
    tmp.replace(state_file)


class Client:
    def __init__(self, state: dict, state_file: Path, budget: int, min_interval: float, wait: bool) -> None:
        self.state = state
        self.state_file = state_file
        self.budget = budget
        self.min_interval = min_interval
        self.wait = wait

        self.session = create_session()
        self.last_request = 0.0

    # number of requests in the last 24 hours, older ones are dropped from the log
    def used(self) -> int:
        cutoff = time.time() - request_window
        self.state["request_log"] = [t for t in self.state["request_log"] if t > cutoff]
        return len(self.state["request_log"])

    def remaining(self) -> int:
        return self.budget - self.used()

    # waits until the next request fits into the budget and keeps the minimum spacing between requests
    def reserve(self) -> None:
        while self.used() >= self.budget:
            free_at = datetime.fromtimestamp(self.state["request_log"][0] + request_window)
            if not self.wait:
                save_state(self.state, self.state_file)
                raise Exception(f"Request budget used up until {free_at:%Y-%m-%d %H:%M:%S}. Re-run later to continue.")
            print(f"  request budget used up, waiting until {free_at:%H:%M:%S}")
            time.sleep(max(1, free_at.timestamp() - time.time()))
        time.sleep(max(0.0, self.last_request + self.min_interval - time.time()))
        self.last_request = time.time()
        self.state["request_log"].append(self.last_request)

    def get(self, path: str, params: dict, retries: int = 6) -> dict:
        for attempt in range(retries):
            self.reserve()
            try:
                resp = self.session.get(base_url + path, params=params, timeout=180)
            except requests.RequestException as e:
                print(f"  {type(e).__name__}, retrying")
                time.sleep(2 ** (attempt + 1))
                continue
            if resp.status_code == 429 or resp.status_code >= 500:
                wait = int(resp.headers.get("Retry-After", 0)) or 30 * (attempt + 1)
                print(f"  HTTP {resp.status_code}, retrying in {wait}s")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()
        raise Exception(f"Giving up on {path} {params}")


# (month, first day, last day) of every month between start and end
def month_ranges(start: date, end: date) -> list[tuple]:
    months = []
    day = date(start.year, start.month, 1)
    while day <= end:
        last = date(day.year, day.month, calendar.monthrange(day.year, day.month)[1])
        months.append((f"{day:%Y-%m}", max(day, start), min(last, end)))
        day = last + timedelta(days=1)
    return months


# article count per month, the api allows at most one year per request
def expected_counts(client: Client, publication_id: int, start: date, end: date) -> dict[str, int]:
    counts = {}
    for year in range(start.year, end.year + 1):
        data = client.get("/articles/counts", {
            "group-by": "month",
            "filter[publication-id]": publication_id,
            "filter[start-date]": max(start, date(year, 1, 1)).isoformat(),
            "filter[end-date]": min(end, date(year, 12, 31)).isoformat(),
        })
        counts.update(data["counts"])
    return counts


# downloads all articles of one month
# the api's next cursor is "strictly older than the last timestamp", which skips articles sharing the boundary
# second, so the download resumes from the cursor + 1 s and drops the overlap by article id
def download_month(client: Client, publication_id: int, first: date, last: date, page_size: int,
                   include_flags: dict) -> list[dict]:
    articles = {}
    cursor = None
    while True:
        params = {
            "filter[publication-id]": publication_id,
            "filter[start-date]": first.isoformat(),
            "filter[end-date]": last.isoformat(),
            "page[size]": page_size,
            **include_flags,
        }
        if cursor:
            params["page[after]"] = cursor
        data = client.get("/articles", params)
        new = [a for a in data["articles"] if a["id"] not in articles]
        for a in new:
            articles[a["id"]] = a

        next_link = data.get("pagination", {}).get("next")
        if not next_link:
            return list(articles.values())
        # the sort key is an internal timestamp (not the returned scanned_at), so it is taken from the next link
        # if a whole page shares one second, it steps past it to avoid looping forever
        oldest = int(parse_qs(urlparse(next_link).query)["page[after]"][0])
        if new and oldest + 1 != cursor:
            cursor = oldest + 1
        else:
            cursor = oldest


# downloads the missing months of one publication, returns False when it stopped because of the request budget
def download_publication(client: Client, publication_id: int, start: date, end: date, out: Path, page_size: int,
                         include_flags: dict, include_ownership: bool) -> bool:
    state = client.state
    publication_state = state["publications"].setdefault(str(publication_id), {"months": {}})
    if "publication" not in publication_state:
        publication = client.get(f"/publications/{publication_id}", {"include-ownership": 1})["publication"]
        publication_state["publication"] = publication

    # expected monthly counts, downloaded again when the date range changes
    counts_range = f"{start}..{end}"
    if publication_state.get("counts_range") != counts_range:
        if not client.wait and client.remaining() < end.year - start.year + 1:
            print("\nStopped: request budget reached. Re-run later to continue.")
            return False
        publication_state["expected"] = expected_counts(client, publication_id, start, end)
        publication_state["counts_range"] = counts_range
        save_state(state, client.state_file)

    name = publication_state["publication"]["name"]
    publication_dir = out / str(publication_id)
    publication_dir.mkdir(exist_ok=True)

    for month, first, last in month_ranges(start, end):
        expected = publication_state["expected"].get(month, 0)
        done = publication_state["months"].get(month)
        if expected == 0 or (done and done["expected"] == expected):
            continue
        pages = expected // page_size + 1
        if not client.wait and client.remaining() < pages:
            print(f"\nStopped: request budget reached (next month needs ~{pages} requests). Re-run later to continue.")
            return False

        articles = download_month(client, publication_id, first, last, page_size, include_flags)
        for a in articles:
            a["has_text"] = bool((a.get("text") or "").strip())
            if include_ownership:
                a["ownership"] = publication_state["publication"].get("ownership")
        write_jsonl(articles, publication_dir / f"{month}.jsonl")

        # every finished month is recorded in the state, so the download can continue after a restart
        with_text = sum(a["has_text"] for a in articles)
        publication_state["months"][month] = {"expected": expected, "downloaded": len(articles), "with_text": with_text}
        save_state(state, client.state_file)

        flag = ""
        if len(articles) != expected:
            flag = f"  <-- expected {expected}"
        print(f"{name} ({publication_id}) {month}: {len(articles)} articles, {with_text} with text{flag}"
              f"  [budget left {client.remaining()}]")
    return True


# downloads every article of the publications month by month, can be stopped and re-run at any time
def main(publication_ids: list[int], start_date: str, end_date: str, out: str, page_size: int = 1000,
         budget: int = 4800, min_interval: float = 1.0, wait: bool = False, include_text: bool = True,
         include_ownership: bool = True) -> None:
    start = date.fromisoformat(start_date)
    end = date.fromisoformat(end_date)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    state_file = out / "state.json"
    state = {}
    if state_file.exists():
        state = json.loads(state_file.read_text())
    state.setdefault("request_log", [])
    state.setdefault("publications", {})

    client = Client(state, state_file, budget, min_interval, wait)
    include_flags = {"include-thumbnail": 1}
    if include_text:
        include_flags["include-text"] = 1
    print(f"Request budget: {client.remaining()} of {budget} left in the last 24 h")

    try:
        for publication_id in publication_ids:
            finished = download_publication(client, publication_id, start, end, out, page_size, include_flags,
                                            include_ownership)
            if not finished:
                break
    except KeyboardInterrupt:
        print("\nInterrupted. Re-run to continue.")
    finally:
        save_state(state, state_file)

    # summary of the downloaded months
    for publication_id in publication_ids:
        publication_state = state["publications"].get(str(publication_id), {})
        months = publication_state.get("months", {})
        todo = [m for m, c in publication_state.get("expected", {}).items()
                if c and months.get(m, {}).get("expected") != c]
        short = [m for m, v in months.items() if v["downloaded"] != v["expected"]]
        downloaded = sum(v["downloaded"] for v in months.values())
        with_text = sum(v.get("with_text", 0) for v in months.values())
        print(f"{publication_id}: {downloaded} articles ({with_text} with text) in {len(months)} months, "
              f"{len(todo)} months left, {len(short)} months with count mismatch")


if __name__ == "__main__":
    PUBLICATION_IDS = new_york_post
    START_DATE = "2010-01-01"
    END_DATE = (datetime.now(timezone.utc).date() - timedelta(days=1)).isoformat()  # yesterday
    OUT = "data/all_news/nyp"
    PAGE_SIZE = 1000
    BUDGET = 4800  # max requests per rolling 24 h, the api limit is ~5000
    MIN_INTERVAL = 1.0  # seconds between requests
    WAIT = False  # True: sleep when the budget is used up instead of stopping
    INCLUDE_TEXT = True
    INCLUDE_OWNERSHIP = True  # publication ownership details in every record (no extra requests, ~0.9 KB per record)

    main(PUBLICATION_IDS, START_DATE, END_DATE, OUT, PAGE_SIZE, BUDGET, MIN_INTERVAL, WAIT, INCLUDE_TEXT,
         INCLUDE_OWNERSHIP)
