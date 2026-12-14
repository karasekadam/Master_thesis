import json
from pathlib import Path

import numpy as np
import pandas as pd

# monthly news sentiment index from article scores and the consumer confidence surveys it is compared with,
# shared by the backtest (cci_backtest.py) and the cci models (cci_models/)

# topic labels of the llm (positive, negative, neutral or not_relevant)
llm_topics = ["labour_market", "household_finances", "prices", "interest_rates_and_credit", "housing", "stock_market",
              "fiscal_policy", "economic_activity", "trade_and_external"]
# all llm labels kept next to the score
llm_label_columns = [*llm_topics, "consumer_survey_report"]
# start of the names of the embedding columns
embedding_prefix = "embedding_"
topic_signs = {"positive": 1.0, "negative": -1.0, "neutral": 0.0, "not_relevant": 0.0}


# sentiment sign and relevance of each topic
def topic_feature_columns(scores: pd.DataFrame, label_columns: list[str]) -> list[pd.Series]:
    columns = []
    for topic in [t for t in llm_topics if t in label_columns]:
        columns.append(scores[topic].map(topic_signs).fillna(0.0))
        columns.append((scores[topic].notna() & (scores[topic] != "not_relevant")).astype(float))
    return columns


# article embeddings of embed_news.py, one float32 column per dimension (embedding_0, embedding_1, ...) next to the
# date and publication, read line by line so that the embeddings are not kept as python lists, the publication is the
# publisher folder, so the feeds (publication ids) of one publisher are one publication
def load_embeddings(embedding_dir: str) -> pd.DataFrame:
    dates, publications, vectors = [], [], []
    for path in sorted(Path(embedding_dir).glob("*/*.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                dates.append(record["date"])
                publications.append(path.parent.name)
                vectors.append(np.asarray(record["embedding"], dtype=np.float32))
    vectors = np.stack(vectors)
    embeddings = pd.DataFrame(vectors, columns=[f"{embedding_prefix}{i}" for i in range(vectors.shape[1])])
    embeddings.insert(0, "date", pd.to_datetime(dates))
    embeddings.insert(1, "publication", publications)
    return embeddings


# loads all labels from the given folder, keeps only selected metric (and the llm labels when present), failed and
# unscored articles are left out, label "embedding" loads the article embeddings of the folder (see load_embeddings),
# the publication is the publisher folder, so the feeds (publication ids) of one publisher are one publication
def load_scores(labelled_dir: str, label: str) -> pd.DataFrame:
    if label == "embedding":
        return load_embeddings(labelled_dir)
    scores = pd.concat([pd.read_json(path, lines=True, convert_dates=["date"]).assign(publication=path.parent.name)
                        for path in sorted(Path(labelled_dir).glob("*/*.jsonl"))], ignore_index=True)
    if "failed" in scores:
        scores = scores[scores["failed"] != True]
    scores = scores.rename(columns={label: "score"})
    # the absa topic labels are saved as json in the topics column, they are unpacked into the llm topic columns
    if "topics" in scores:
        topics = scores["topics"].map(json.loads)
        for topic in llm_topics:
            scores[topic] = topics.map(lambda t: t[topic]["label"])
    columns = ["date", "publication", "score", *[c for c in llm_label_columns if c in scores]]
    scores = scores[columns].dropna(subset=["score"])
    return scores


# scores of several sentiment datasets in one frame (name -> (labelled folder, label)), only date, publication and
# score of every article, the name of its dataset is in the source column
def load_sources(datasets: dict[str, tuple[str, str]]) -> pd.DataFrame:
    sources = [load_scores(labelled_dir, label)[["date", "publication", "score"]].assign(source=name)
               for name, (labelled_dir, label) in datasets.items()]
    return pd.concat(sources, ignore_index=True)


# articles with their period (release window), only the periods with at least min_articles articles
def period_articles(scores: pd.DataFrame, period: pd.Series, min_articles: int) -> pd.DataFrame:
    df = scores.assign(period=period).dropna(subset=["period"])
    df = df[df.groupby("period")["period"].transform("size") >= min_articles]
    return df


# To reduce the impact of different positivity of each publisher, so for each publisher it is estimated the effect of
# the publisher to the average of its sentiment and the final news index is estimated without this bias.
def fixed_effect_index(scores: pd.DataFrame, period: pd.Series, min_articles: int) -> tuple[pd.Series, pd.Series]:
    df = period_articles(scores, period, min_articles)
    publication_effect = pd.Series(0.0, index=df.index)
    for _ in range(1000):
        period_effect = (df["score"] - publication_effect).groupby(df["period"]).transform("mean")
        new_effect = (df["score"] - period_effect).groupby(df["publication"]).transform("mean")
        converged = np.abs(new_effect - publication_effect).max() < 1e-12
        publication_effect = new_effect
        if converged:
            break

    index = period_effect.groupby(df["period"]).first()
    publication_effects = publication_effect.groupby(df["publication"]).first()
    return index.sort_index(), publication_effects


# mean article score of every period
def mean_index(scores: pd.DataFrame, period: pd.Series, min_articles: int) -> pd.Series:
    df = period_articles(scores, period, min_articles)
    index = df.groupby("period")["score"].mean()
    return index.sort_index()


def last_tuesday(month: pd.Period) -> pd.Timestamp:
    day = (month + 1).to_timestamp() - pd.Timedelta(days=1)
    return day - pd.Timedelta(days=(day.weekday() - 1) % 7)


# assigns article to the month before cci publication, the month (pd.Period) of every article
def release_window(dates: pd.Series, release_dates: dict) -> pd.Series:
    months = pd.period_range(dates.min().to_period("M") - 1, dates.max().to_period("M") + 1, freq="M")
    releases = pd.DatetimeIndex([release_dates.get(m, last_tuesday(m)) for m in months])
    i = releases.searchsorted(dates, side="right")
    return pd.Series(months[i], index=dates.index)


def load_survey(csv_file: str, column: str = "value") -> tuple:
    df = pd.read_csv(csv_file)
    df = df.assign(**{column: pd.to_numeric(df[column], errors="coerce")})
    df = df.dropna(subset=[column])
    if "year" in df:
        df.index = pd.PeriodIndex.from_fields(year=df["year"], month=df["month"], freq="M")
    else:
        df.index = pd.PeriodIndex(pd.to_datetime(df["month"]), freq="M")

    if "release_date" in df:
        releases = pd.to_datetime(df["release_date"])
    else:
        releases = pd.Series(dtype="datetime64[ns]")
    return df[column], releases.to_dict()
