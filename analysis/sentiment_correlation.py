import pandas as pd

from common.news_index import load_scores, load_survey, mean_index, release_window


# pearson correlation of the mean article score of every release window with the survey index of the same month, over
# all months with both, and of their month to month changes (only changes between two consecutive months with both)
def main(datasets: dict[str, tuple[str, str]], survey_csv: str, survey_column: str) -> pd.DataFrame:
    cci, releases = load_survey(survey_csv, survey_column)
    table = {}
    for name, (labelled_dir, label) in datasets.items():
        scores = load_scores(labelled_dir, label)
        index = mean_index(scores, release_window(scores["date"], releases), min_articles=1)
        both = pd.concat([index.rename("index"), cci.rename("cci")], axis=1).dropna()

        # changes on the full month range, so a change over a missing month is nan and not counted
        months = pd.period_range(both.index.min(), both.index.max(), freq="M")
        changes = both.reindex(months).diff()

        table[name] = {"correlation": both["index"].corr(both["cci"]),
                       "change_correlation": changes["index"].corr(changes["cci"])}
    table = pd.DataFrame(table).T
    print(table.round(3).to_string())
    return table


if __name__ == "__main__":
    # name -> (folder written by label_news.py, measure used as the article score)
    DATASETS = {
        "finbert_mean": ("data/sentiment/finbert", "mean"),
        "lexicon_mean": ("data/sentiment/lexicon_pmi", "mean"),
        "roberta_hartmann_mean": ("data/sentiment/roberta_hartmann", "mean"),
        "siebert_mean": ("data/sentiment/siebert", "mean"),
        "absa_mention_mean": ("data/sentiment/absa", "mention_mean"),
        # "absa_topics_mean": ("data/sentiment/absa_topic_names", "mean"),
        "llm_net_share": ("data/sentiment/llm_qwen3.8-27b_api", "net_share"),
        "llm_overall": ("data/sentiment/llm_qwen3.8-27b_api", "overall"),
    }
    SURVEY_CSV = "data/cci/michigan/michigan_sentiment.csv"
    SURVEY_COLUMN = "ics_all"

    main(DATASETS, SURVEY_CSV, SURVEY_COLUMN)
