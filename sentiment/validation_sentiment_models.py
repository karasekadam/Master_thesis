import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from common.text_cleaning import normalize_text
from sentiment_models.AbsaTopicModel import AbsaTopicModel, AbsaTopicNameModel
from sentiment_models.BertModels import FinBertModel, RobertaModel, SiebertModel
from sentiment_models.LexiconModel import LexiconModel
from sentiment_models.LLMTopicModel import LLMTopicModel
from sentiment_models.SentimentModel import SentimentModel

"""
source https://www.kaggle.com/datasets/heeraldedhia/us-economic-news-articles
Sanity evaluation of the sentiment models on sentiment labelled economic news articles
"""


def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="latin-1")
    df["text"] = df["text"].fillna("").str.replace("</br>", "\n", regex=False)
    return df


def rated_mask(df: pd.DataFrame) -> pd.Series:
    return (df["relevance"] == "yes") & df["positivity"].notna()


def unpack_articles(df: pd.DataFrame) -> list[dict]:
    return [{"id": r.articleid, "date": r.date, "publication": r.articleid.split("_")[0], "title": r.headline,
             "text": normalize_text(r.headline, r.text)} for r in df.itertuples()]


# runs sentiment prediction model on input articles, saved in chunks
# returns the seconds of the scoring and the number of articles scored in this call
def predict(model: SentimentModel, articles: list[dict], predictions_file: Path,
            chunk: int) -> tuple[float, int]:
    done = set()
    if predictions_file.exists():
        done = set(pd.read_csv(predictions_file, usecols=["id"])["id"])
    missing = [a for a in articles if a["id"] not in done]

    progress_bar = tqdm(total=len(missing), desc=f"Running {model.name}", unit="article")
    start_time = time.time()
    for i in range(0, len(missing), chunk):
        part = missing[i: i + chunk]
        predictions = model.score(part)
        predictions.insert(0, "id", [a["id"] for a in part])
        predictions.to_csv(predictions_file, mode="a", header=not predictions_file.exists(), index=False)
        progress_bar.update(len(part))
    end_time = time.time()
    progress_bar.close()
    return end_time - start_time, len(missing)


"""
Runs sentiment classification of all models on the validation dataset. Classification is done on the labelled articles,
the unlabelled articles are used for training of the model if needed (Lexicon based model)
"""
def run_sentiment_classification(models: list[SentimentModel], df: pd.DataFrame, predictions_dir: Path, chunk: int) -> None:
    predictions_dir.mkdir(parents=True, exist_ok=True)
    rated = unpack_articles(df[rated_mask(df)])
    unrated = unpack_articles(df[~rated_mask(df)])
    print(f"{len(rated)} rated articles are scored, {len(unrated)} unrated articles are used for training")

    measures_file = predictions_dir / "measures.json"
    measures = {}
    if measures_file.exists():
        measures = json.loads(measures_file.read_text())
    # seconds of the scoring and the scored articles of every model summed over all runs, so that a run continued
    # after a stop still gives the time per article
    times_file = predictions_dir / "times.json"
    times = {}
    if times_file.exists():
        times = json.loads(times_file.read_text())

    for model in models:
        predictions_file = predictions_dir / f"{model.name}.csv"
        if model.trainable:
            model.fit(unrated)
        seconds, articles = predict(model, rated, predictions_file, chunk)
        model_times = times.setdefault(model.name, {"seconds": 0.0, "articles": 0})
        model_times["seconds"] += seconds
        model_times["articles"] += articles
        times_file.write_text(json.dumps(times, indent=2))
        # aggregation measures applied by the model
        measures[model.name] = model.measures
        measures_file.write_text(json.dumps(measures, indent=2))


# articles are negative / neutral / positive when rated < 5, = 5, > 5, the model's classes are its lowest and
# highest scores in the same proportions as the ratings (ties are broken by the order of the articles)
def macro_f1(ratings: pd.Series, scores: pd.Series) -> float:
    actual = np.sign(ratings - 5)
    num_of_negative = (actual < 0).sum()
    num_of_positive = (actual > 0).sum()
    rank = scores.rank(method="first")
    predicted = np.where(rank <= num_of_negative, -1, np.where(rank > len(scores) - num_of_positive, 1, 0))

    f1 = []
    for c in [-1, 0, 1]:
        tp = ((predicted == c) & (actual == c)).sum()
        precision = tp / max((predicted == c).sum(), 1)
        recall = tp / max((actual == c).sum(), 1)
        if tp:
            f1.append(2 * precision * recall / (precision + recall))
        else:
            f1.append(0.0)
    return float(np.mean(f1))


# metrics as in table 2 of shapiro, sudhof & wilson (2020), coverage = share of the rated articles with a score
def metrics(ratings: pd.Series, scores: pd.Series) -> dict[str, float]:
    ok = scores.notna()
    ratings = ratings[ok]
    scores = scores[ok]
    return {
        "articles": int(ok.sum()),
        "coverage": ok.mean(),
        "spearman": scores.corr(ratings, method="spearman"),
        "macro_f1": macro_f1(ratings, scores),
    }


# metrics of every measure of every model in <predictions_dir>/measures.json against the human ratings, saved to
# out_file, min_confidence keeps only the articles whose rating the crowd workers agreed on enough
def evaluate(df: pd.DataFrame, predictions_dir: Path, out_file: Path) -> None:
    rated = df[rated_mask(df)]
    ratings = rated.set_index("articleid")["positivity"]

    table = {}
    measures = json.loads((predictions_dir / "measures.json").read_text())
    times_file = predictions_dir / "times.json"
    times = json.loads(times_file.read_text()) if times_file.exists() else {}
    for model_name, model_measures in measures.items():
        predictions = pd.read_csv(predictions_dir / f"{model_name}.csv").set_index("id")
        predictions = predictions.reindex(ratings.index)
        # seconds per article of the model
        model_times = times.get(model_name, {"seconds": 0.0, "articles": 0})
        seconds_per_article = model_times["seconds"] / model_times["articles"] if model_times["articles"] else math.nan
        for measure in model_measures:
            table[f"{model_name}:{measure}"] = metrics(ratings, predictions[measure].astype(float))
            table[f"{model_name}:{measure}"]["seconds_per_article"] = seconds_per_article

    table = pd.DataFrame(table).T
    table.to_csv(out_file, index_label="variant")
    print("\n" + table.round(3).to_string())


# predicts with the models into <out>/predictions and evaluates all predictions there into <out>/metrics.csv
def main(models: list[SentimentModel], out: str, dataset_file: str = "data/US-Economic-News.csv", chunk: int = 50) -> None:
    out = Path(out)
    df = load_dataset(dataset_file)
    run_sentiment_classification(models, df, out / "predictions", chunk)
    evaluate(df, out / "predictions", out / "metrics.csv")


if __name__ == "__main__":
    MODELS = [LexiconModel(), FinBertModel(), RobertaModel(), SiebertModel(), AbsaTopicModel(), AbsaTopicNameModel(),
              LLMTopicModel()]
    OUT = "data/us-economic-news-articles"
    DATASET_FILE = "data/US-Economic-News.csv"
    CHUNK = 50

    main(MODELS, OUT, DATASET_FILE, CHUNK)
