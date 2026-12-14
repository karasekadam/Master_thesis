from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from common.plot_colors import series_colors
from common.news_index import load_scores, load_survey, mean_index, release_window


# mean article score of every release window for every sentiment dataset, one panel per dataset with its own y scale
# (the datasets have different score ranges), saved to out_file and shown
def plot_sentiment_means(datasets: dict[str, tuple[str, str]], survey_csv: str, survey_column: str,
                         out_file: str) -> None:
    if len(datasets) > len(series_colors):
        raise ValueError(f"at most {len(series_colors)} datasets can be plotted, got {len(datasets)}")
    _, releases = load_survey(survey_csv, survey_column)
    num_of_rows = (len(datasets) + 1) // 2

    fig, axes = plt.subplots(num_of_rows, 2, figsize=(14, 2.5 * num_of_rows), sharex=True)
    axes = axes.flatten()
    for ax, color, (name, (labelled_dir, label)) in zip(axes, series_colors, datasets.items()):
        scores = load_scores(labelled_dir, label)
        index = mean_index(scores, release_window(scores["date"], releases), min_articles=1)
        ax.plot(index.index.to_timestamp(), index, color=color, linewidth=2)
        ax.grid(axis="y", color="#e5e4df", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(name, fontsize=10)
    for ax in axes[len(datasets):]:
        ax.set_visible(False)
    fig.suptitle("Monthly mean sentiment by dataset")
    fig.tight_layout()

    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=200)
    plt.show()


if __name__ == "__main__":
    # name -> (folder written by label_news.py, measure used as the article score)
    DATASETS = {
        "finbert_mean": ("data/sentiment/finbert", "mean"),
        "lexicon_mean": ("data/sentiment/lexicon_pmi", "mean"),
        "roberta_hartmann_mean": ("data/sentiment/roberta_hartmann", "mean"),
        "siebert_mean": ("data/sentiment/siebert", "mean"),
        "absa_mention_mean": ("data/sentiment/absa", "mention_mean"),
        # "absa_topics_mean": ("data/sentiment/absa_topic_names", "mean"),
        # "llm_net_share": ("data/sentiment/llm_qwen3.8-27b_api", "net_share"),
        "llm_overall": ("data/sentiment/llm_qwen3.8-27b_api", "overall"),
    }
    SURVEY_CSV = "data/cci/michigan/michigan_sentiment.csv"  # only for the release dates of the months
    SURVEY_COLUMN = "ics_all"
    OUT_FILE = "data/exploration/sentiment_means.png"

    plot_sentiment_means(DATASETS, SURVEY_CSV, SURVEY_COLUMN, OUT_FILE)
