import json
import math
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from common.text_cleaning import normalize_text
from news_processing.filter_news import ArticleRelevanceFilter, parlacap_econ_topics


def save_sample(articles: list[dict], sample_file: Path) -> None:
    # saves through a temporary file, so the hand labels can never be lost
    tmp = sample_file.with_suffix(".part")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(articles, f, indent=2, ensure_ascii=False)
    tmp.replace(sample_file)


# confusion matrix, accuracy, precision, recall and f1 of the predictions against the hand labels
# metrics of the relevant class, 0 when it is never predicted or never true
def metrics(predicted: list[bool], truth: list[bool]) -> dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(truth, predicted, labels=[False, True]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(truth, predicted, average="binary", pos_label=True,
                                                               zero_division=0)
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "accuracy": accuracy_score(truth, predicted),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


# labels the articles with one relevance filter, every method saves cci_relevant_<method>, parlacap also saves its
# most probable topic and the summed probability of the economic topics (parlacap_econ_score), from which its label
# comes
def label_articles(articles: list[dict], relevance_filter: ArticleRelevanceFilter, method: str) -> None:
    label = f"cci_relevant_{method}"
    texts = [normalize_text(article.get("title"), article.get("text")) for article in articles]
    if method == "parlacap":
        # the topics are predicted once and the label is derived from them
        for article, article_topics in zip(articles, relevance_filter.predict_topics(texts)):
            article[label] = relevance_filter.parlacap_relevance(article_topics)
            article["parlacap_topic"] = article_topics[0][0]
            article["parlacap_econ_score"] = round(sum(score for topic, score in article_topics
                                                       if topic in parlacap_econ_topics), 3)
    else:
        for article, relevant in zip(articles, relevance_filter.score_texts(texts)):
            article[label] = relevant


# how many articles of each predicted parlacap topic were labelled relevant by hand
def print_topics(articles: list[dict]) -> None:
    topic_counts = {}  # topic -> [relevant, total]
    for article in articles:
        counts = topic_counts.setdefault(article["parlacap_topic"], [0, 0])
        counts[0] += article["relevant"]
        counts[1] += 1
    print(f"\n{'parlacap topic':25} {'articles':>8} {'relevant by hand':>17}")
    for topic, (relevant, total) in sorted(topic_counts.items(), key=lambda x: x[1][1], reverse=True):
        print(f"{topic:25} {total:>8} {relevant:>17}")


# labels the hand labelled sample with the relevance filters and compares them with the hand labels
# the labels are saved in the sample, labels already there are not computed again unless recompute = True, which
# runs every filter on all articles of the sample and so measures its run time (seconds is empty for the filters
# not run in this call)
# the table with the confusion matrix, the percentages and the run times is printed and saved to out_file, with the
# filter used for the sentiment models (zero_shot run only on the lexicon positive articles) as lexicon+zero_shot
def main(sample_file: str, out_file: str, methods: list[str], threshold: float = 0.5, batch_size: int = 8,
         use_gpu: bool = True, recompute: bool = False) -> None:
    sample_file = Path(sample_file)
    with open(sample_file, encoding="utf-8") as f:
        articles = json.load(f)

    seconds = {}
    for method in methods:
        missing = [article for article in articles if recompute or f"cci_relevant_{method}" not in article]
        if not missing:
            continue
        print(f"{method}: labelling {len(missing)} articles")
        relevance_filter = ArticleRelevanceFilter(method, threshold, batch_size, use_gpu)
        start_time = time.time()
        label_articles(missing, relevance_filter, method)
        end_time = time.time()
        seconds[method] = end_time - start_time
        save_sample(articles, sample_file)

    labelled = [article for article in articles if article["relevant"] is not None]
    truth = [article["relevant"] for article in labelled]
    predictions = {method: [bool(article[f"cci_relevant_{method}"]) for article in labelled] for method in methods}
    if "lexicon" in methods and "zero_shot" in methods:
        predictions["lexicon+zero_shot"] = [lexicon and zero_shot for lexicon, zero_shot
                                            in zip(predictions["lexicon"], predictions["zero_shot"])]

    rows = []
    for method, predicted in predictions.items():
        m = metrics(predicted, truth)
        rows.append({
            "model": method,
            "tp": m["tp"],
            "fp": m["fp"],
            "fn": m["fn"],
            "tn": m["tn"],
            "accuracy_%": round(100 * m["accuracy"], 1),
            "precision_%": round(100 * m["precision"], 1),
            "recall_%": round(100 * m["recall"], 1),
            "f1_%": round(100 * m["f1"], 1),
            "seconds": round(seconds[method], 1) if method in seconds else math.nan,
        })
    table = pd.DataFrame(rows)
    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_file, index=False)

    print(f"\n{len(truth)} hand labelled articles, {sum(truth)} relevant")
    print(table.to_string(index=False))
    print(f"\nalways 'not relevant' would have accuracy {1 - sum(truth) / max(len(truth), 1):.2f}")
    if "parlacap" in methods:
        print_topics(labelled)


if __name__ == "__main__":
    SAMPLE_FILE = "data/labeling/sample_100.json"
    OUT_FILE = "data/labeling/sample_100_metrics.csv"
    METHODS = ["lexicon", "econodetect", "zero_shot", "parlacap"]
    THRESHOLD = 0.5  # only for econodetect, zero_shot and parlacap
    BATCH_SIZE = 8
    USE_GPU = True
    RECOMPUTE = False  # True = run every filter again on the whole sample, for its run time

    main(SAMPLE_FILE, OUT_FILE, METHODS, THRESHOLD, BATCH_SIZE, USE_GPU, RECOMPUTE)
