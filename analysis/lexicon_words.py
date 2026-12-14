import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from common.news_data import load_relevant_articles, month_files
from common.news_index import load_survey, release_window
from sentiment_models.LexiconModel import LexiconModel, is_negation, words


# news (pmi) lexicon of the lexicon model, fitted on all relevant articles as in label_news.py and saved to
# lexicon_file, later runs read it from the file
def fitted_model(files: list[Path], relevance_label: str, lexicon_file: Path) -> LexiconModel:
    model = LexiconModel()
    if lexicon_file.exists():
        model.news = json.loads(lexicon_file.read_text(encoding="utf-8"))
        return model
    articles = [article for path in tqdm(files, desc="Reading the training articles", unit="month")
                for article in load_relevant_articles(path, relevance_label)]
    model.fit(articles)
    lexicon_file.parent.mkdir(parents=True, exist_ok=True)
    lexicon_file.write_text(json.dumps(model.news), encoding="utf-8")
    return model


# score of every word occurrence of an article as in LexiconModel.article_score (lm, then hl, then the news lexicon,
# sign flipped after a negation in the 3 preceding words), the contributions of the words sum to the article score
def word_scores(model: LexiconModel, tokens: list[str]) -> list[tuple[str, float]]:
    scores = []
    for i, word in enumerate(tokens):
        score = model.lm.get(word) or model.hl.get(word) or model.news.get(word, 0.0)
        if score and any(is_negation(t) for t in tokens[max(0, i - 3): i]):
            score = -score
        if score:
            scores.append((word, score))
    return scores


# words of the month with the largest positive and negative contribution, the contribution of a word is the sum of
# its scores divided by the article length over the articles of the month, divided by the number of articles, so it
# is the part of the mean lexicon index of the month that comes from the word
def top_words(stats: dict, top: int) -> pd.DataFrame:
    table = pd.DataFrame({"contribution": pd.Series(stats["contribution"]) / stats["articles"],
                          "count": pd.Series(stats["count"]),
                          "mean_score": pd.Series(stats["score"]) / pd.Series(stats["count"])})
    table = table.rename_axis("word").reset_index()
    positive = table[table["contribution"] > 0].nlargest(top, "contribution").assign(sentiment="positive")
    negative = table[table["contribution"] < 0].nsmallest(top, "contribution").assign(sentiment="negative")
    rows = pd.concat([positive, negative])
    rows["rank"] = rows.groupby("sentiment").cumcount() + 1
    return rows[["sentiment", "rank", "word", "contribution", "count", "mean_score"]]


def empty_stats() -> dict:
    return {"contribution": Counter(), "score": Counter(), "count": Counter(), "articles": 0}


# adds the word scores of the articles to the stats
def add_articles(stats: dict, model: LexiconModel, articles: list[dict]) -> None:
    for article in articles:
        tokens = words(article["text"])
        if not tokens:
            continue
        stats["articles"] += 1
        for word, score in word_scores(model, tokens):
            stats["contribution"][word] += score / len(tokens)
            stats["score"][word] += score
            stats["count"][word] += 1


# most impactful words of the lexicon sentiment on the relevant articles of the test months (release windows of the
# survey from start_month that have the survey value, as in the backtest), the overall top words are printed and the
# top words of every month are saved to out_csv (month, sentiment, rank, word, contribution, count, mean_score)
def main(news_dir: str, relevance_label: str, lexicon_file: str, survey_csv: str, survey_column: str,
         start_month: str, top: int, out_csv: str) -> pd.DataFrame:
    files = month_files(Path(news_dir))
    model = fitted_model(files, relevance_label, Path(lexicon_file))
    cci, releases = load_survey(survey_csv, survey_column)
    test_months = {m for m in cci.index if m >= pd.Period(start_month, "M")}

    # the calendar months go in order over all publishers, a release window month is complete after its calendar
    # month, then its top words are kept and its stats are added to the overall stats
    overall = empty_stats()
    windows = defaultdict(empty_stats)
    monthly = []
    by_month = defaultdict(list)
    for path in files:
        by_month[path.stem].append(path)
    for calendar_month in tqdm(sorted(by_month), desc="Scoring the words", unit="month"):
        for path in by_month[calendar_month]:
            articles = load_relevant_articles(path, relevance_label)
            if not articles:
                continue
            article_windows = release_window(pd.to_datetime(pd.Series([a["date"] for a in articles])), releases)
            for window in article_windows.unique():
                if window in test_months:
                    add_articles(windows[window], model,
                                 [a for a, w in zip(articles, article_windows) if w == window])
        for window in sorted(w for w in windows if w <= pd.Period(calendar_month, "M")):
            stats = windows.pop(window)
            monthly.append(top_words(stats, top).assign(month=window))
            for key in ["contribution", "score", "count"]:
                overall[key].update(stats[key])
            overall["articles"] += stats["articles"]
    for window in sorted(windows):
        stats = windows.pop(window)
        monthly.append(top_words(stats, top).assign(month=window))
        for key in ["contribution", "score", "count"]:
            overall[key].update(stats[key])
        overall["articles"] += stats["articles"]

    monthly = pd.concat(monthly, ignore_index=True)
    monthly = monthly[["month", "sentiment", "rank", "word", "contribution", "count", "mean_score"]]
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    monthly.to_csv(out_csv, index=False)

    overall_top = top_words(overall, top)
    print(f"{overall['articles']:,} relevant articles in {monthly['month'].nunique()} months")
    for sentiment in ["positive", "negative"]:
        print(f"\n{sentiment}")
        print(overall_top[overall_top["sentiment"] == sentiment].drop(columns="sentiment").to_string(index=False))
    return overall_top


if __name__ == "__main__":
    NEWS_DIR = "data/filtered_news"
    RELEVANCE_LABEL = "cci_relevant_zero_shot"  # the articles labelled by label_news.py
    LEXICON_FILE = "data/news_sentiment/news_lexicon_pmi.json"  # fitted once, then read
    SURVEY_CSV = "data/cci/michigan/michigan_sentiment.csv"
    SURVEY_COLUMN = "ics_all"
    START = "2016-01"  # first test month as in the backtest
    TOP = 20  # words per sentiment
    OUT_CSV = "data/exploration/lexicon_words_monthly.csv"

    main(NEWS_DIR, RELEVANCE_LABEL, LEXICON_FILE, SURVEY_CSV, SURVEY_COLUMN, START, TOP, OUT_CSV)
