from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from common.news_data import month_files, read_jsonl


# number of relevant articles (all articles if relevance_label is None) of every publisher in every month
# of the filtered news (<news_dir>/<publisher>/<YYYY-MM>.jsonl), rows are months, columns are publishers
def monthly_article_counts(news_dir: str, relevance_label: str | None) -> pd.DataFrame:
    counts = {}
    for path in month_files(Path(news_dir)):
        n = sum(1 for article in read_jsonl(path) if relevance_label is None or article.get(relevance_label))
        counts.setdefault(path.parent.name, {})[pd.Period(path.stem, freq="M")] = n
    counts = pd.DataFrame(counts).fillna(0).astype(int).sort_index()
    return counts


# stacked bars of the relevant articles (all articles if relevance_label is None) per month,
# one color per publisher, saved to out_file and shown
def plot_articles_by_month(news_dir: str, relevance_label: str | None, out_file: str) -> None:
    counts = monthly_article_counts(news_dir, relevance_label)
    counts = counts[counts.sum().sort_values(ascending=False).index]  # largest publishers at the bottom
    months = counts.index.to_timestamp()
    colors = plt.get_cmap("tab20").colors

    fig, ax = plt.subplots(figsize=(14, 6))
    bottom = pd.Series(0, index=counts.index)
    for i, publisher in enumerate(counts.columns):
        ax.bar(months, counts[publisher], width=25, bottom=bottom, color=colors[i % len(colors)], label=publisher)
        bottom = bottom + counts[publisher]
    ax.set_xlabel("Month")
    ax.set_ylabel("Articles")
    ax.set_title(f"Articles per month")
    ax.legend(ncol=2, fontsize=8, loc="upper left")
    fig.tight_layout()

    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=200)
    plt.show()


# one survey column (e.g. ics_all of the Michigan survey) from start_year up to the last downloaded month,
# saved to out_file and shown
def plot_survey(survey_csv: str, survey_column: str, start_year: int, out_file: str) -> None:
    survey = pd.read_csv(survey_csv)
    survey = survey[survey["year"] >= start_year]
    months = pd.to_datetime(dict(year=survey["year"], month=survey["month"], day=1))

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(months, survey[survey_column], color="#0b0b0b", linewidth=2)
    ax.grid(axis="y", color="#e5e4df", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("Month")
    ax.set_ylabel(survey_column)
    ax.set_title(f"{survey_column} from {start_year}")
    fig.tight_layout()

    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=200)
    plt.show()


if __name__ == "__main__":
    NEWS_DIR = "data/filtered_news"
    RELEVANCE_LABEL = "cci_relevant_zero_shot"  # only the articles labelled by the sentiment models, None for all articles
    OUT_FILE = "data/exploration/articles_by_month.png"

    plot_articles_by_month(NEWS_DIR, RELEVANCE_LABEL, OUT_FILE)
    SURVEY_CSV = "data/cci/michigan/michigan_sentiment.csv"
    plot_survey(SURVEY_CSV, "ics_all", 2010, "data/exploration/michigan_ics_all.png")
