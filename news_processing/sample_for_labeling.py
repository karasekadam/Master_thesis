import json
import random
from pathlib import Path

from tqdm import tqdm


# counts article lines from bytes without parsing the json
def count_article_lines(path: Path) -> int:
    num_of_lines = 0
    with open(path, "rb") as f:
        block = f.read(16 * 1024 * 1024)
        while block:
            num_of_lines += block.count(b"\n")
            block = f.read(16 * 1024 * 1024)
    return num_of_lines


# finds line numbers for articles whose selected label is true, without parsing the json
def find_labelled_article_lines(path: Path, label: str) -> list[int]:
    pattern = f'"{label}": true'.encode("utf-8")
    with open(path, "rb") as f:
        return [line_number for line_number, line in enumerate(f) if pattern in line]


# selects random article positions and maps them to line numbers in each file
def select_article_lines(line_counts: list[int], num_of_articles: int, seed: int) -> dict[int, set[int]]:
    chosen = sorted(random.Random(seed).sample(range(sum(line_counts)), num_of_articles))
    chosen_lines = {}  # file index -> line numbers
    file_start = 0
    i = 0
    for file_index, count in enumerate(line_counts):
        while i < len(chosen) and chosen[i] < file_start + count:
            chosen_lines.setdefault(file_index, set()).add(chosen[i] - file_start)
            i += 1
        file_start += count
    return chosen_lines


# random articles from <news_dir>/<publisher>/<YYYY-MM>.jsonl saved to a json list with an empty field for the hand label
# every article has the same chance to be chosen, so big publishers are represented more
# with required_label only the articles with that label true are sampled, e.g. "cci_relevant_lexicon", the labels
# themselves are not saved, so that they do not influence the hand labelling
def main(news_dir: str, output_file: str, num_of_articles: int = 500, seed: int = 42,
         publishers: list[str] | None = None, required_label: str | None = None) -> None:
    news_dir = Path(news_dir)
    output_file = Path(output_file)
    if output_file.exists():
        raise Exception(f"{output_file} already exists, delete it or choose another name so that no labels are lost")

    files = sorted(news_dir.glob("*/*.jsonl"))
    if publishers is not None:
        files = [path for path in files if path.parent.name in publishers]
    if required_label is None:
        line_counts = [count_article_lines(path) for path in tqdm(files, desc="Counting articles", unit="file")]
        candidate_lines = None
    else:
        candidate_lines = [find_labelled_article_lines(path, required_label)
                           for path in tqdm(files, desc=f"Finding {required_label} articles", unit="file")]
        line_counts = [len(lines) for lines in candidate_lines]
    print("Number of articles: ", sum(line_counts))

    # positions among the candidate articles of a file are turned into its line numbers
    chosen_lines = select_article_lines(line_counts, num_of_articles, seed)
    if candidate_lines is not None:
        chosen_lines = {file_index: {candidate_lines[file_index][i] for i in positions}
                        for file_index, positions in chosen_lines.items()}

    # reads only the chosen lines
    rows = []
    for file_index in tqdm(sorted(chosen_lines), desc="Reading articles", unit="file"):
        path = files[file_index]
        with open(path, encoding="utf-8") as f:
            for line_number, line in enumerate(f):
                if line_number not in chosen_lines[file_index]:
                    continue
                article = json.loads(line)
                rows.append({
                    "id": article["id"],
                    "publisher": path.parent.name,
                    "month": path.stem,
                    "date": (article.get("published_at") or article["scanned_at"])[:10],
                    "title": article["title"],
                    "url": article["url"],
                    "text": article["text"],
                    "relevant": None,
                })

    # shuffles so that the articles are not labelled publisher by publisher
    random.Random(seed).shuffle(rows)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    print(f"Saved {len(rows)} articles to {output_file}")


if __name__ == "__main__":
    NEWS_DIR = "data/filtered_news"
    OUTPUT_FILE = "data/labeling/sample_lexicon_100.json"
    NUM_OF_ARTICLES = 100
    SEED = 42  # the same seed gives the same sample
    PUBLISHERS = None  # e.g. ["cnn", "nytimes"], None = all publishers
    REQUIRED_LABEL = "cci_relevant_lexicon"  # None = all articles

    main(NEWS_DIR, OUTPUT_FILE, NUM_OF_ARTICLES, SEED, PUBLISHERS, REQUIRED_LABEL)
