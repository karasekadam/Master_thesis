import json
from pathlib import Path

from common.text_cleaning import normalize_text

# reading and writing the downloaded news, <news_dir>/<publisher>/<YYYY-MM>.jsonl with one article per line
# an article record is the input of every sentiment model: id, date ("YYYY-MM-DD"), publication, title and the
# cleaned text (title and body)


def article_record(article: dict) -> dict:
    return {
        "id": article["id"],
        "date": (article.get("published_at") or article["scanned_at"])[:10],
        "publication": article["publication_id"],
        "title": article["title"],
        "text": normalize_text(article.get("title"), article.get("text")),
    }


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


# writes through a temporary file, so that an interrupted write does not corrupt the file
def write_jsonl(records: list[dict], path: Path) -> None:
    tmp = path.with_suffix(".part")
    with open(tmp, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    tmp.replace(path)


# month files of the publishers, None = all publishers
def month_files(news_dir: Path, publishers: list[str] | None = None) -> list[Path]:
    files = sorted(news_dir.glob("*/*.jsonl"))
    if publishers is not None:
        files = [path for path in files if path.parent.name in publishers]
    return files


# records of the articles of a month file with relevance_label true
def load_relevant_articles(path: Path, relevance_label: str) -> list[dict]:
    return [article_record(article) for article in read_jsonl(path) if article.get(relevance_label)]
