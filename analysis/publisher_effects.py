import pandas as pd

from common.news_index import fixed_effect_index, load_scores, load_survey, release_window


# publisher fixed effects of the fixed effects index (score = month effect + publisher effect + rest) of every dataset
# estimated on all its articles, also in the score std and with the raw mean score and the number of articles, the
# publishers are the publisher folders of load_scores
def main(datasets: dict[str, tuple[str, str]], survey_csv: str, survey_column: str,
         min_articles: int) -> dict[str, pd.DataFrame]:
    _, releases = load_survey(survey_csv, survey_column)
    tables = {}
    for dataset_name, (labelled_dir, label) in datasets.items():
        scores = load_scores(labelled_dir, label)
        windows = release_window(scores["date"], releases)
        _, effects = fixed_effect_index(scores, windows, min_articles)
        by_publication = scores.groupby("publication")["score"]
        table = pd.DataFrame({"effect": effects, "effect_in_std": effects / scores["score"].std(),
                              "raw_mean": by_publication.mean(), "articles": by_publication.size()})
        table = table.sort_values("effect")
        print(f"\n{dataset_name} (score mean {scores['score'].mean():.3f}, std {scores['score'].std():.3f})")
        print(table.round(3).to_string())
        tables[dataset_name] = table
    return tables


if __name__ == "__main__":
    # name -> (folder written by label_news.py, measure used as the article score)
    DATASETS = {
        #"finbert_mean": ("data/sentiment/finbert", "mean"),
        #"lexicon_mean": ("data/sentiment/lexicon_pmi", "mean"),
        #"roberta_hartmann_mean": ("data/sentiment/roberta_hartmann", "mean"),
        #"siebert_mean": ("data/sentiment/siebert", "mean"),
        #"absa_mention_mean": ("data/sentiment/absa", "mention_mean"),
        #"absa_topics_mean": ("data/sentiment/absa_topic_names", "mean"),
        #"llm_net_share": ("data/sentiment/llm_qwen3.8-27b_api", "net_share"),
        "llm_overall": ("data/sentiment/llm_qwen3.8-27b_api", "overall"),
    }
    SURVEY_CSV = "data/cci/michigan/michigan_sentiment.csv"
    SURVEY_COLUMN = "ics_all"
    MIN_ARTICLES = 5  # months with fewer articles are left out, as min5 of the regression model rows

    main(DATASETS, SURVEY_CSV, SURVEY_COLUMN, MIN_ARTICLES)
