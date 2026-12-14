import json
import sys
import time
from pathlib import Path

import requests

api_root = "https://www.newsmatics.com"
base_url = api_root + "/news-index/api/v1"
token_file = Path(__file__).parent.parent / "newsmatics_token.txt"


def load_token() -> str:
    return token_file.read_text().strip()


# session with the api token in its headers
def create_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"Authorization": "Bearer " + load_token(), "Accept": "application/json"})
    return session


# gets json from the api, waits and retries when the api is overloaded
def get_json(session: requests.Session, url: str, params: dict | None = None, retries: int = 6) -> dict:
    for attempt in range(retries):
        resp = session.get(url, params=params, timeout=60)
        if resp.status_code == 429 or resp.status_code >= 500:
            wait = int(resp.headers.get("Retry-After", 0)) or 2 ** (attempt + 1)
            print(f"  HTTP {resp.status_code}, retrying in {wait}s")
            time.sleep(wait)
            continue
        resp.raise_for_status()
        return resp.json()
    resp.raise_for_status()


# for testing newsmatics api endpoint, prints the status, the url and the answer
def main(endpoint: str, params: dict | None = None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    session = create_session()
    resp = session.get(base_url + "/" + endpoint.lstrip("/"), params=params, timeout=60)
    print(resp.status_code, resp.url)
    try:
        body = json.dumps(resp.json(), indent=2, ensure_ascii=False)
    except ValueError:
        body = resp.text
    print(body)


if __name__ == "__main__":
    ENDPOINT = "/articles/949619024"
    PARAMS = {"include-text": 1}

    main(ENDPOINT, PARAMS)
