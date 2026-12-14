from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from analysis.publisher_effects import main as publisher_effects

# publisher folder -> name shown in the plot
publisher_names = {
    "abc": "ABC",
    "bbc_news": "BBC News",
    "buzzfeed": "BuzzFeed",
    "cbs": "CBS",
    "cnn": "CNN",
    "fox_news": "Fox News",
    "huffpost": "HuffPost",
    "msn": "MSN",
    "nbc": "NBC",
    "npr": "NPR",
    "nyp": "New York Post",
    "nytimes": "New York Times",
    "usa_today": "USA Today",
    "washington_post": "Washington Post",
    "wsj": "Wall Street Journal",
    "yahoo": "Yahoo"
}


# red for negative and blue for positive effect, gray for publishers with too few articles
def bar_color(effect: float, articles: int, reliable_articles: int) -> str:
    if articles < reliable_articles:
        return "#b5b4ae"
    if effect < 0:
        return "#e34948"
    return "#2a78d6"


# horizontal bars of the publisher effects, the most negative publisher is at the top
def plot_effects(df: pd.DataFrame, reliable_articles: int, out_file: str) -> None:
    df = df.sort_values("effect", ascending=False)
    names = [f"{publisher_names[publisher]} ({articles:,})" for publisher, articles in zip(df.index, df["articles"])]
    colors = [bar_color(effect, articles, reliable_articles) for effect, articles in zip(df["effect"], df["articles"])]

    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    bars = ax.barh(names, df["effect"], color=colors, height=0.7)
    ax.bar_label(bars, labels=[f"{effect:.3f}".replace("-", "−") for effect in df["effect"]], padding=3,
                 fontsize=9)
    ax.axvline(0, color="#52514e", linewidth=0.8)

    ax.margins(x=0.18, y=0.02)
    ax.set_xlabel("Publisher effect")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e1e0d9", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)

    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file)
    plt.show()


def main(dataset: tuple[str, str], survey_csv: str, survey_column: str, min_articles: int, reliable_articles: int,
         out_file: str) -> None:
    tables = publisher_effects({"dataset": dataset}, survey_csv, survey_column, min_articles)
    plot_effects(tables["dataset"], reliable_articles, out_file)


if __name__ == "__main__":
    # the same settings as in publisher_effects.py
    DATASET = ("data/sentiment/llm_qwen3.8-27b_api", "overall")
    SURVEY_CSV = "data/cci/michigan/michigan_sentiment.csv"
    SURVEY_COLUMN = "ics_all"
    MIN_ARTICLES = 5
    RELIABLE_ARTICLES = 100  # publishers with fewer articles are gray
    OUT_FILE = "data/exploration/publisher_effects_llm.pdf"

    main(DATASET, SURVEY_CSV, SURVEY_COLUMN, MIN_ARTICLES, RELIABLE_ARTICLES, OUT_FILE)
