import hashlib
import json
import re
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit

from tqdm import tqdm

from common.news_data import read_jsonl, write_jsonl
from common.text_cleaning import normalize_text, split_into_chunks

# url parameters that only track where the reader came from, other parameters identify content (e.g. abc's ?id=)
tracking_params = {"ref", "partner", "src", "smid", "mod", "intcmp", "intc_type", "srcref", "cid", "lite", "station",
                   "iid", "_r", ".tsrc", "ocid", "cmpid", "ftag"}
econ_categories = {
    "general_economy": ["economy", "economic", "recession", "gdp", "economic growth", "downturn"],
    "prices": ["inflation", "deflation", "cost of living", "consumer prices", "food prices", "gas prices"],
    "employment": ["unemployment", "jobs report", "job market", "layoffs", "hiring", "wages", "payrolls"],
    "households": ["consumer confidence", "consumer sentiment", "household income", "consumer spending",
                   "household debt", "personal income", "retail sales"],
    "rates_and_credit": ["interest rates", "federal reserve", "mortgage rates", "borrowing costs", "student loans"],
    "housing": ["home prices", "housing market", "rent", "foreclosure"],
    "markets": ["stock market", "dow jones", "s&p 500", "nasdaq", "retirement savings"]
}
# all econ_categories terms in one regex, longer terms first so that "economic growth" is not cut to "economic"
econ_terms = sorted({term for terms in econ_categories.values() for term in terms}, key=len, reverse=True)
econ_regex = re.compile(r'(?<!\w)(?:' + "|".join(re.escape(term) for term in econ_terms) + r')(?!\w)')
# zero-shot topics compete with each other, the relevance score is the sum of the economic ones
zero_shot_topics = ["economy", "business", "finance", "jobs", "prices and inflation", "politics", "sports",
                    "entertainment", "crime", "health", "science and technology", "international affairs", "lifestyle",
                    "weather"]
zero_shot_econ_topics = ["economy", "business", "finance", "jobs", "prices and inflation"]
zero_shot_words = 150  # only the start of the article is classified
# cap topics of parlacap that cover the economic news of households: macroeconomics, jobs and wages (labor), housing
# market and rents (housing), banks, stocks and consumer credit (domestic commerce) and tariffs (foreign trade),
# like with zero_shot the relevance score is the sum of their probabilities
parlacap_econ_topics = ["Macroeconomics", "Labor", "Housing", "Domestic Commerce", "Foreign Trade"]
# label of the economic articles of econodetect, its other label is "no"
econodetect_relevant_label = "yes"
filter_methods = ["lexicon", "econodetect", "zero_shot", "parlacap"]


# removes the scheme, "www.", trailing slash and tracking parameters from an article url
def normalize_article_url(url: str) -> str:
    parts = urlsplit(url.strip().lower())
    host = parts.netloc.removeprefix("www.")
    path = re.sub(r'(/index\.html?)?/*$', "", parts.path)
    query = [(k, v) for k, v in parse_qsl(parts.query)
             if k not in tracking_params and not k.startswith(("utm_", "ns_"))]
    if query:
        return host + path + "?" + urlencode(sorted(query))
    return host + path


# creates a stable fingerprint after normalizing whitespace and letter case
def article_text_fingerprint(text: str) -> str:
    text = " ".join(text.lower().split())
    return hashlib.md5(text.encode("utf-8")).hexdigest()


# article is relevant when it mentions at least min_matches different econ_terms
def lexicon_relevance(text: str, min_matches: int = 1) -> bool:
    text = (text or "").lower()
    matches = set(econ_regex.findall(text))
    return len(matches) >= min_matches


class ArticleRelevanceFilter:
    def __init__(self, method: str, threshold: float = 0.5, batch_size: int = 8, use_gpu: bool = True) -> None:
        self.method = method
        self.threshold = threshold
        self.batch_size = batch_size
        self.use_gpu = use_gpu
        self.classifier = None  # hugging face pipeline, it holds the model and its tokenizer

    def load(self) -> None:
        import torch
        from transformers import pipeline

        if self.method == "econodetect":
            task = "text-classification"
            model_name = "samchain/EconoDetect-US"
        elif self.method == "zero_shot":
            task = "zero-shot-classification"
            model_name = "facebook/bart-large-mnli"
        else:
            # parlacap, 21 cap major topics + other, trained on parliamentary speeches
            task = "text-classification"
            model_name = "classla/ParlaCAP-Topic-Classifier"
        device = 0 if self.use_gpu and torch.cuda.is_available() else -1
        self.classifier = pipeline(task, model=model_name, device=device)

    # parlacap topic probabilities averaged over the chunks of each article, sorted from the most probable
    def predict_topics(self, texts: list[str]) -> list[list[tuple[str, float]]]:
        if self.classifier is None:
            self.load()
        chunks_by_article = [split_into_chunks(text, self.classifier.tokenizer)[0] for text in texts]
        flat_chunks = [chunk for article_chunks in chunks_by_article for chunk in article_chunks]
        predictions = self.classifier(flat_chunks, batch_size=self.batch_size, truncation=True, max_length=512,
                                      top_k=None)

        results = []
        position = 0
        for article_chunks in chunks_by_article:
            topic_scores = {}
            for prediction_set in predictions[position:position + len(article_chunks)]:
                for prediction in prediction_set:
                    score = prediction["score"] / len(article_chunks)
                    topic_scores[prediction["label"]] = topic_scores.get(prediction["label"], 0.0) + score
            position += len(article_chunks)
            results.append(sorted(topic_scores.items(), key=lambda x: x[1], reverse=True))
        return results

    # an article is relevant when the probabilities of the economic cap topics together reach the threshold
    def parlacap_relevance(self, article_topics: list[tuple[str, float]]) -> bool:
        return sum(score for topic, score in article_topics if topic in parlacap_econ_topics) >= self.threshold

    def score_texts(self, texts: list[str]) -> list[bool]:
        if self.method == "lexicon":
            return [lexicon_relevance(text) for text in texts]
        if self.method == "parlacap":
            return [self.parlacap_relevance(article_topics) for article_topics in self.predict_topics(texts)]
        if self.classifier is None:
            self.load()

        if self.method == "zero_shot":
            # the topics compete (multi_label=False), relevant when the economic topics together reach the threshold
            starts = [" ".join((text or "").split()[:zero_shot_words]) for text in texts]
            predictions = self.classifier(starts, candidate_labels=zero_shot_topics,
                                          hypothesis_template="This article is about {}.",
                                          batch_size=self.batch_size, truncation=True, multi_label=False)
            if isinstance(predictions, dict):
                predictions = [predictions]
            results = []
            for prediction in predictions:
                topic_scores = dict(zip(prediction["labels"], prediction["scores"]))
                results.append(sum(topic_scores[topic] for topic in zero_shot_econ_topics) >= self.threshold)
            return results

        chunks_by_article = [split_into_chunks(text, self.classifier.tokenizer)[0] for text in texts]
        flat_chunks = [chunk for article_chunks in chunks_by_article for chunk in article_chunks]
        predictions = self.classifier(flat_chunks, batch_size=self.batch_size, truncation=True, top_k=None)

        results = []
        position = 0
        for article_chunks in chunks_by_article:
            chunk_predictions = predictions[position:position + len(article_chunks)]
            position += len(article_chunks)
            chunk_scores = []
            for prediction_set in chunk_predictions:
                if isinstance(prediction_set, dict):
                    prediction_set = [prediction_set]
                for prediction in prediction_set:
                    if prediction["label"] == econodetect_relevant_label:
                        chunk_scores.append(prediction["score"])
            # the relevance probability is averaged over the chunks, like the parlacap topic probabilities
            results.append(sum(chunk_scores) / max(len(chunk_scores), 1) >= self.threshold)
        return results

# relevance labels (cci_relevant_* attributes) of the articles in an output file, by article id
def load_relevance_labels(path: Path) -> dict[int, dict]:
    return {article["id"]: {k: v for k, v in article.items() if k.startswith("cci_relevant_")}
            for article in read_jsonl(path)}


# drops short articles and duplicates, then adds cci_relevant to each retained article
def filter_publisher(publisher_dir: Path, out_dir: Path, min_words: int,
                     relevance_filters: dict[str, ArticleRelevanceFilter],
                     lexicon_positive_only: list[str]) -> dict[str, int]:
    publisher = publisher_dir.name
    files = sorted(publisher_dir.glob("*/*.jsonl"))
    counts = {"articles": 0, "too_short": 0, "duplicates": 0, "kept": 0}
    label_counts = {}

    # reads all articles, remembers only the position (file, line) of the long enough ones
    candidates = []
    for path in tqdm(files, desc=f"{publisher}: reading", unit="file"):
        with open(path, encoding="utf-8") as f:
            for line_number, line in enumerate(f):
                article = json.loads(line)
                counts["articles"] += 1
                text = article.get("text") or ""
                if len(text.split()) < min_words:
                    counts["too_short"] += 1
                    continue
                candidates.append((article["scanned_at"], normalize_article_url(article["url"]),
                                   article_text_fingerprint(text), path, line_number))

    # keeps the latest scan of every url and text
    candidates = sorted(candidates, key=lambda x: x[0], reverse=True)
    kept_by_file = {}  # file -> kept line numbers
    seen_urls = set()
    seen_texts = set()
    for scanned_at, url, text, path, line_number in candidates:
        if url in seen_urls or text in seen_texts:
            counts["duplicates"] += 1
            continue
        seen_urls.add(url)
        seen_texts.add(text)
        if path not in kept_by_file:
            kept_by_file[path] = set()
        kept_by_file[path].add(line_number)
    counts["kept"] = sum(len(lines) for lines in kept_by_file.values())

    # copies retained articles into one file per month and adds the relevance label
    out_dir.mkdir(parents=True, exist_ok=True)
    files_by_month = {}
    for path in files:
        month = path.stem
        files_by_month.setdefault(month, []).append(path)
    for month in tqdm(sorted(files_by_month), desc=f"{publisher}: writing", unit="month"):
        articles = []
        for path in files_by_month[month]:
            kept_lines = kept_by_file.get(path, set())
            with open(path, encoding="utf-8") as f:
                for line_number, line in enumerate(f):
                    if line_number in kept_lines:
                        articles.append(json.loads(line))
        out_file = out_dir / f"{month}.jsonl"
        if not articles:
            out_file.unlink(missing_ok=True)
            continue

        # takes over the labels of a previous run, so that only the missing labels are computed
        previous_labels = load_relevance_labels(out_file)
        for article in articles:
            article.update(previous_labels.get(article["id"], {}))
        write_jsonl(articles, out_file)
        add_relevance_labels(articles, out_file, relevance_filters, lexicon_positive_only)
        count_labels(articles, label_counts)
    counts["labels"] = label_counts
    return counts


# adds the missing cci_relevant_<method> labels, the file is saved after every method, so an interrupted run keeps
# the finished labels
# methods in lexicon_positive_only label only the articles with cci_relevant_lexicon true, the other articles stay
# without their label
def add_relevance_labels(articles: list[dict], out_file: Path, relevance_filters: dict[str, ArticleRelevanceFilter],
                         lexicon_positive_only: list[str]) -> None:
    for method, relevance_filter in relevance_filters.items():
        label = f"cci_relevant_{method}"
        missing = [article for article in articles if label not in article]
        if method in lexicon_positive_only:
            missing = [article for article in missing if article.get("cci_relevant_lexicon")]
        if not missing:
            continue
        texts = [normalize_text(article.get("title"), article.get("text")) for article in missing]
        relevant_labels = relevance_filter.score_texts(texts)
        for article, relevant in zip(missing, relevant_labels):
            article[label] = relevant
        write_jsonl(articles, out_file)


# counts the relevant and not relevant articles of every cci_relevant_<method> label
def count_labels(articles: list[dict], label_counts: dict[str, dict]) -> None:
    for article in articles:
        for key, value in article.items():
            if key.startswith("cci_relevant_"):
                method = key.removeprefix("cci_relevant_")
                counts = label_counts.setdefault(method, {"relevant": 0, "not_relevant": 0})
                if value:
                    counts["relevant"] += 1
                else:
                    counts["not_relevant"] += 1


# only adds the missing relevance labels to the already filtered <out_dir>/<YYYY-MM>.jsonl files, returns the label
# counts of the publisher
def label_publisher(out_dir: Path, relevance_filters: dict[str, ArticleRelevanceFilter],
                    lexicon_positive_only: list[str]) -> dict[str, dict]:
    label_counts = {}
    for path in tqdm(sorted(out_dir.glob("*.jsonl")), desc=f"{out_dir.name}: labelling", unit="month"):
        articles = read_jsonl(path)
        add_relevance_labels(articles, path, relevance_filters, lexicon_positive_only)
        count_labels(articles, label_counts)
    return label_counts


def print_label_stats(stats: dict[str, dict]) -> None:
    methods = sorted({method for c in stats.values() for method in c.get("labels", {})})
    for method in methods:
        print(f"\n{'publisher':18} {method + ' relevant':>22} {'not relevant':>13} {'share':>7}")
        total = [0, 0]
        for name, c in sorted(stats.items()):
            if method not in c.get("labels", {}):
                continue
            relevant = c["labels"][method]["relevant"]
            not_relevant = c["labels"][method]["not_relevant"]
            total[0] += relevant
            total[1] += not_relevant
            print(f"{name:18} {relevant:>22,} {not_relevant:>13,} {relevant / max(relevant + not_relevant, 1):>7.1%}")
        print(f"{'TOTAL':18} {total[0]:>22,} {total[1]:>13,} {total[0] / max(total[0] + total[1], 1):>7.1%}")


def print_stats(stats: dict[str, dict]) -> None:
    print(f"\n{'publisher':18} {'articles':>11} {'too short':>11} {'duplicates':>11} {'kept':>11}")
    for name, c in sorted(stats.items()):
        print(f"{name:18} {c['articles']:>11,} {c['too_short']:>11,} {c['duplicates']:>11,} {c['kept']:>11,}")
    total = {}
    for key in ["articles", "too_short", "duplicates", "kept"]:
        total[key] = sum(c[key] for c in stats.values())
    print(f"{'TOTAL':18} {total['articles']:>11,} {total['too_short']:>11,} {total['duplicates']:>11,} "
          f"{total['kept']:>11,}")
    print_label_stats(stats)


# cleans <input_dir>/<publisher>/<publication id>/<YYYY-MM>.jsonl into <output_dir>/<publisher>/<YYYY-MM>.jsonl
# the month files are rewritten on every run, but relevance labels already in them are kept and not computed again
# counts are saved to <output_dir>/filter_stats.json
# with skip_filtering the input is not read again and only the missing labels are added to the files in output_dir
# methods in lexicon_positive_only are run only on the articles the lexicon labelled relevant, so the lexicon labels
# must exist already or "lexicon" must be before them in relevance_methods
def main(input_dir: str, output_dir: str, min_words: int = 100, publishers: list[str] | None = None,
         relevance_methods: list[str] = ["zero_shot"], relevance_threshold: float = 0.5, batch_size: int = 8,
         use_gpu: bool = True, skip_filtering: bool = False, lexicon_positive_only: list[str] = ["zero_shot"]) -> None:
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    stats_file = output_dir / "filter_stats.json"
    stats = {}
    if stats_file.exists():
        stats = json.loads(stats_file.read_text())

    relevance_filters = {}
    for method in relevance_methods:
        if method not in filter_methods:
            raise Exception(f"Unknown relevance method {method}, use one of {filter_methods}")
        relevance_filters[method] = ArticleRelevanceFilter(method, relevance_threshold, batch_size, use_gpu)
    if "lexicon" in lexicon_positive_only:
        raise Exception("lexicon can not be run only on its own positive labels")

    # the step 1 counts of a previous run are kept, only the label counts are updated
    if skip_filtering:
        out_dirs = [d for d in sorted(output_dir.iterdir()) if d.is_dir() and any(d.glob("*.jsonl"))]
        for out_dir in out_dirs:
            if publishers is None or out_dir.name in publishers:
                stats.setdefault(out_dir.name, {})["labels"] = label_publisher(out_dir, relevance_filters,
                                                                               lexicon_positive_only)
                stats_file.write_text(json.dumps(stats, indent=2))
        print_label_stats(stats)
        return

    # publisher folders are the ones with <publication id>/<YYYY-MM>.jsonl files
    publisher_dirs = [d for d in sorted(input_dir.iterdir()) if d.is_dir() and any(d.glob("*/*.jsonl"))]
    for publisher_dir in publisher_dirs:
        if publishers is None or publisher_dir.name in publishers:
            stats[publisher_dir.name] = filter_publisher(publisher_dir, output_dir / publisher_dir.name, min_words,
                                                          relevance_filters, lexicon_positive_only)
            stats_file.write_text(json.dumps(stats, indent=2))

    print_stats(stats)


if __name__ == "__main__":
    INPUT_DIR = "data/all_news"
    OUTPUT_DIR = "data/filtered_news"
    MIN_WORDS = 100
    PUBLISHERS = None
    RELEVANCE_METHODS = ["zero_shot"]  # filter_methods: "lexicon", "econodetect", "zero_shot", "parlacap"
    RELEVANCE_THRESHOLD = 0.5
    BATCH_SIZE = 8
    USE_GPU = True
    SKIP_FILTERING = True  # only add the missing labels to the files already in OUTPUT_DIR
    LEXICON_POSITIVE_ONLY = ["zero_shot"]  # methods run only on articles with cci_relevant_lexicon true

    main(INPUT_DIR, OUTPUT_DIR, MIN_WORDS, PUBLISHERS, RELEVANCE_METHODS, RELEVANCE_THRESHOLD, BATCH_SIZE, USE_GPU,
         SKIP_FILTERING, LEXICON_POSITIVE_ONLY)
