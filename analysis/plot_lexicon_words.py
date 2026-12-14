from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import squarify
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize

from analysis.lexicon_words import main as lexicon_words

# red for negative, gray for zero and blue for positive mean score of a word
score_colors = LinearSegmentedColormap.from_list("score", ["#e34948", "#f0efec", "#2a78d6"])


# overall top words of the lexicon sentiment, calculated once and saved to words_csv, later runs read it from the file
def load_words(words_csv: Path, news_dir: str, relevance_label: str, lexicon_file: str, survey_csv: str,
               survey_column: str, start_month: str, top: int, monthly_csv: str) -> pd.DataFrame:
    if words_csv.exists():
        return pd.read_csv(words_csv, keep_default_na=False)
    df = lexicon_words(news_dir, relevance_label, lexicon_file, survey_csv, survey_column, start_month, top,
                       monthly_csv)
    words_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(words_csv, index=False)
    return df


# writes the word into its rectangle (in pixels), the font is reduced until the word fits
def add_label(ax: plt.Axes, word: str, rect: dict) -> None:
    label = ax.text(rect["x"] + rect["dx"] / 2, rect["y"] + rect["dy"] / 2, word, ha="center", va="center",
                    color="#0b0b0b")
    for font_size in range(14, 4, -1):
        label.set_fontsize(font_size)
        size = label.get_window_extent()
        if size.width <= 0.9 * rect["dx"] and size.height <= 0.9 * rect["dy"]:
            return
    print("Word does not fit: ", word)


# treemap of the words with the largest positive and negative contribution, one panel per sentiment, the area is the
# size of the contribution (same scale in both panels) and the color is the mean score of the word
def plot_words(df: pd.DataFrame, top: int, out_file: str) -> None:
    df = df[df["rank"] <= top]
    positive = df[df["sentiment"] == "positive"]
    negative = df[df["sentiment"] == "negative"]

    # the panels have the same width, so their heights are proportional to the sums of the contributions
    heights = [positive["contribution"].abs().sum(), negative["contribution"].abs().sum()]
    fig, axes = plt.subplots(2, 1, figsize=(7, 8), height_ratios=heights, layout="constrained")
    for ax, name in zip(axes, ["Positive contribution", "Negative contribution"]):
        ax.set_title(name, fontsize=11, loc="left")
        ax.axis("off")

    norm = Normalize(vmin=-1, vmax=1)
    colorbar = fig.colorbar(ScalarMappable(norm=norm, cmap=score_colors), ax=axes, location="bottom", fraction=0.03,
                            aspect=40)
    colorbar.set_label("Mean score of the word")
    colorbar.outline.set_visible(False)

    # fixes the layout, so the size of the panels in pixels is known
    fig.canvas.draw()
    fig.set_layout_engine("none")

    for ax, words in zip(axes, [positive, negative]):
        panel = ax.get_window_extent()
        ax.set_xlim(0, panel.width)
        ax.set_ylim(panel.height, 0)
        areas = squarify.normalize_sizes(words["contribution"].abs().tolist(), panel.width, panel.height)
        rects = squarify.squarify(areas, 0, 0, panel.width, panel.height)
        for rect, word, mean_score in zip(rects, words["word"], words["mean_score"]):
            ax.add_patch(plt.Rectangle((rect["x"], rect["y"]), rect["dx"], rect["dy"],
                                       facecolor=score_colors(norm(mean_score)), edgecolor="white", linewidth=1.5))
            add_label(ax, word, rect)

    Path(out_file).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file)
    plt.show()


def main(words_csv: str, news_dir: str, relevance_label: str, lexicon_file: str, survey_csv: str, survey_column: str,
         start_month: str, top: int, monthly_csv: str, out_file: str) -> None:
    df = load_words(Path(words_csv), news_dir, relevance_label, lexicon_file, survey_csv, survey_column, start_month,
                    top, monthly_csv)
    plot_words(df, top, out_file)


if __name__ == "__main__":
    # the same settings as in lexicon_words.py
    NEWS_DIR = "data/filtered_news"
    RELEVANCE_LABEL = "cci_relevant_zero_shot"
    LEXICON_FILE = "data/news_sentiment/news_lexicon_pmi.json"
    SURVEY_CSV = "data/cci/michigan/michigan_sentiment.csv"
    SURVEY_COLUMN = "ics_all"
    START = "2016-01"
    TOP = 15  # words per sentiment, delete WORDS_CSV after increasing it
    MONTHLY_CSV = "data/exploration/lexicon_words_monthly_top30.csv"
    WORDS_CSV = "data/exploration/lexicon_words_overall.csv"
    OUT_FILE = "data/exploration/lexicon_words_treemap.pdf"

    main(WORDS_CSV, NEWS_DIR, RELEVANCE_LABEL, LEXICON_FILE, SURVEY_CSV, SURVEY_COLUMN, START, TOP, MONTHLY_CSV,
         OUT_FILE)
