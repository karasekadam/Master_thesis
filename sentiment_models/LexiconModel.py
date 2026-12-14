import math
import re
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm
from vaderSentiment.vaderSentiment import NEGATE, SentimentIntensityAnalyzer

from common.text_cleaning import sentence_end
from sentiment_models.SentimentModel import SentimentModel

# lexicon model of Shapiro, Sudhof & Wilson (2020), "Measuring News Sentiment", FRBSF Working Paper 2017-01
# https://fraser.stlouisfed.org/files/docs/historical/frbsf/workingpapers/frbsf_wp2017-01.pdf (sections 3.2-3.6):
# article score = average word score, words scored by the Loughran-McDonald lexicon, then Hu-Liu, then a news
# lexicon built from the training articles with pmi, a score flips sign after a negation

lm_url = "https://raw.githubusercontent.com/nickderobertis/pysentiment/master/pysentiment2/static/LM.csv"
hl_url = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/opinion_lexicon.zip"

word_regex = re.compile(r"[a-z]+(?:'[a-z]+)?")
negations = set(NEGATE)


def words(text: str) -> list[str]:
    return word_regex.findall(text.lower().replace("’", "'"))


def is_negation(word: str) -> bool:
    return word in negations or word.endswith("n't")


def download_file(url: str, path: Path) -> Path:
    if not path.exists():
        resp = requests.get(url, timeout=120)
        resp.raise_for_status()
        path.write_bytes(resp.content)
    return path


def load_lm(path: Path) -> dict[str, int]:
    lm = pd.read_csv(path)
    lexicon = {w.lower(): -1 for w in lm.loc[lm["Negative"] > 0, "Word"]}
    lexicon.update({w.lower(): 1 for w in lm.loc[lm["Positive"] > 0, "Word"]})
    return lexicon


def load_hl(path: Path) -> dict[str, int]:
    lexicon = {}
    with zipfile.ZipFile(path) as z:
        for name, value in [("negative-words.txt", -1), ("positive-words.txt", 1)]:
            lines = z.read(f"opinion_lexicon/{name}").decode("latin-1").splitlines()
            # lines starting with ; are the file's comment header
            lexicon.update({line.strip(): value for line in lines if line.strip() and not line.startswith(";")})
    return lexicon


def sentence_label(compound: float) -> str:
    if compound >= 0.05:
        return "positive"
    elif compound <= -0.05:
        return "negative"
    else:
        return "neutral"


# log p(w,c) / (p(w) p(c)), p(w) cancels in the difference of the two classes, +1 smooths zero counts
def pmi(word: str, label: str, counts: dict[str, Counter], total: int, p_class: dict[str, float]) -> float:
    return math.log((counts[label][word] + 1) / total / p_class[label])


class LexiconModel(SentimentModel):
    def __init__(self, lexicon_dir: str = "data/news_sentiment") -> None:
        super().__init__("lexicon_pmi", True, ["mean"])

        lexicon_dir = Path(lexicon_dir)
        lexicon_dir.mkdir(parents=True, exist_ok=True)
        self.lm = load_lm(download_file(lm_url, lexicon_dir / "LM.csv"))
        self.hl = load_hl(download_file(hl_url, lexicon_dir / "opinion_lexicon.zip"))
        self.news = {}

    # news lexicon: every word of the training articles scored by PMI(w, positive) - PMI(w, negative) scaled to
    # [-1, 1], the sentences are labelled with vader extended with the lm and hl words
    def fit(self, articles: list[dict]) -> None:
        vader = SentimentIntensityAnalyzer()
        for word, score in {**self.hl, **self.lm}.items():
            vader.lexicon.setdefault(word, 2.0 * score)  # vader valences run from -4 to 4

        # counts words in positive, neutral and negative sentences
        counts = {"positive": Counter(), "neutral": Counter(), "negative": Counter()}
        sentences = Counter()
        for article in tqdm(articles, desc="Labelling sentences with VADER", unit="article"):
            for sentence in sentence_end.split(article["text"]):
                label = sentence_label(vader.polarity_scores(sentence)["compound"])
                sentences[label] += 1
                counts[label].update(words(sentence))

        total = sum(sum(c.values()) for c in counts.values())
        num_of_sentences = sum(sentences.values())
        p_class = {label: n / num_of_sentences for label, n in sentences.items()}

        vocabulary = set().union(*counts.values())
        lexicon = {}
        for word in vocabulary:
            lexicon[word] = pmi(word, "positive", counts, total, p_class) - pmi(word, "negative", counts, total, p_class)
        scale = max(abs(v) for v in lexicon.values())
        self.news = {word: v / scale for word, v in lexicon.items()}

    # average word score, a word is scored by lm, then hl, then the news lexicon, its score flips sign when one of
    # the 3 preceding words is a negation
    def article_score(self, tokens: list[str]) -> float:
        total = 0.0
        for i, word in enumerate(tokens):
            score = self.lm.get(word) or self.hl.get(word) or self.news.get(word, 0.0)
            if score and any(is_negation(t) for t in tokens[max(0, i - 3): i]):
                score = -score
            total += score
        return total / len(tokens)

    def score(self, articles: list[dict]) -> pd.DataFrame:
        return pd.DataFrame({"mean": [self.article_score(words(a["text"])) for a in articles]})
