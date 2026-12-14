from pathlib import Path

from tqdm import tqdm

from common.news_data import month_files, read_jsonl, write_jsonl


# copies the articles of <news_dir>/<publisher>/<YYYY-MM>.jsonl with relevance_label true into
# <out_dir>/<publisher>/<YYYY-MM>.jsonl, the articles are copied whole, so label_news.py reads the smaller folder the
# same way, months without a relevant article get no file
def main(news_dir: str, out_dir: str, relevance_label: str = "cci_relevant_zero_shot") -> None:
    news_dir = Path(news_dir)
    out_dir = Path(out_dir)
    total = 0
    kept = 0
    for path in tqdm(month_files(news_dir), desc="Copying the relevant articles", unit="month"):
        articles = read_jsonl(path)
        relevant = [article for article in articles if article.get(relevance_label)]
        total += len(articles)
        kept += len(relevant)
        if relevant:
            out_file = out_dir / path.parent.name / path.name
            out_file.parent.mkdir(parents=True, exist_ok=True)
            write_jsonl(relevant, out_file)
    print(f"{kept:,} of {total:,} articles with {relevance_label} copied to {out_dir}")


if __name__ == "__main__":
    NEWS_DIR = "data/filtered_news"
    OUT_DIR = "data/relevant_news"
    RELEVANCE_LABEL = "cci_relevant_zero_shot"

    main(NEWS_DIR, OUT_DIR, RELEVANCE_LABEL)
