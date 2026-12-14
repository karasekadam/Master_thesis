import json
import math
import re

import pandas as pd

from common.text_cleaning import first_words, sentence_end, split_into_chunks
from sentiment_models.Classifier import Classifier
from sentiment_models.SentimentModel import SentimentModel
from sentiment_models.household_topics import household_topics
from sentiment_models.sentiment_measures import calculate_net_sentiment_measures, part_measures

# aspect based sentiment: every sentence mentioning a term of a household topic is classified by an absa model
# (yangheng/deberta-v3-base-absa-v1.1) with the term as the aspect, the topic label of an article comes from the
# mean probabilities of its mentions
# the absa model was trained on reviews, so its polarity is the opinion about the term, which need not be the
# direction for households (e.g. "unemployment fell"), check_absa_direction.py shows how it reads economic news

# terms of the household topics, a longer term wins over a shorter one inside it, so that
# "home prices" is housing and not prices and "unemployment benefits" is fiscal policy and not the labour market
topic_terms = {
    "labour_market": ["unemployment", "unemployment rate", "jobless", "jobless claims", "jobs", "job market",
                      "jobs report", "hiring", "layoffs", "laid off", "payrolls", "employment", "labor market",
                      "labour market", "wages", "wage growth", "salaries", "workers"],
    "household_finances": ["household income", "disposable income", "personal income", "incomes", "savings",
                           "consumer spending", "household spending", "household debt", "consumer debt",
                           "paychecks", "family budgets", "household budgets"],
    "prices": ["inflation", "prices", "consumer prices", "cost of living", "gas prices", "gasoline", "food prices",
               "grocery prices", "energy prices", "rent", "rents", "consumer price index"],
    "interest_rates_and_credit": ["interest rates", "interest rate", "federal reserve", "the fed", "rate hike",
                                  "rate hikes", "rate cut", "rate cuts", "mortgage rates", "borrowing costs",
                                  "credit", "loans", "credit card", "credit cards", "student loans"],
    "housing": ["housing market", "housing", "home prices", "house prices", "home sales", "home values",
                "homebuyers", "real estate", "housing starts"],
    "stock_market": ["stock market", "stocks", "shares", "share prices", "stock prices", "dow", "s&p 500",
                     "nasdaq", "wall street", "401(k)"],
    "fiscal_policy": ["taxes", "tax", "tax cuts", "tax increases", "stimulus", "stimulus checks",
                      "government shutdown", "shutdown", "debt ceiling", "social security", "unemployment benefits",
                      "federal budget", "government spending", "food stamps"],
    "economic_activity": ["economy", "economic growth", "gdp", "recession", "growth", "business conditions",
                          "uncertainty", "economic outlook"],
    "trade_and_external": ["tariffs", "tariff", "trade war", "trade", "trade deal", "exports", "imports", "dollar",
                           "global economy", "world economy"],
}
term_topic = {term: topic for topic, terms in topic_terms.items() for term in terms}
# alternatives longest first, so that the longest term matches
term_regex = re.compile(r"(?<![\w&])(?:" + "|".join(re.escape(term) for term in sorted(term_topic, key=len,
                                                                                         reverse=True))
                        + r")(?![\w&])", re.IGNORECASE)

# (sentence, term, topic) of every term mention in the text
def mentions(text: str) -> list[tuple[str, str, str]]:
    found = []
    for sentence in sentence_end.split(text):
        for match in term_regex.finditer(sentence):
            term = match.group(0).lower()
            found.append((sentence, term, term_topic[term]))
    return found


# every mention of a topic term is classified with the term as the aspect, a topic has the
# label of the mean probabilities of its mentions, measures of an article:
#   net_share, balance and sum for the topic labels (see calculate_net_sentiment_measures)
#   topic_mean                mean of the topic scores P(positive) - P(negative) of the topics with a mention
#   mention_mean              mean P(positive) - P(negative) of all mentions
class AbsaTopicModel(SentimentModel):
    def __init__(self, model_name: str = "yangheng/deberta-v3-base-absa-v1.1", max_words: int = 700,
                 batch_size: int = 64) -> None:
        super().__init__("absa", False, ["net_share", "balance", "sum", "topic_mean", "mention_mean"])
        self.model_name = model_name
        self.max_words = max_words  # the same text as for the llm
        self.batch_size = batch_size

        self.absa = None

    # label of every topic from the mean probabilities of its mentions, not_relevant without a mention
    # score = mean P(positive) - mean P(negative), None without a mention
    def topic_labels(self, topic_mentions: list[tuple[str, dict[str, float]]]) -> dict:
        topics = {}
        for topic in household_topics:
            probabilities = [p for t, p in topic_mentions if t == topic]
            if not probabilities:
                topics[topic] = {"label": "not_relevant", "score": None, "mentions": 0}
                continue
            mean = {label: sum(p[label] for p in probabilities) / len(probabilities)
                    for label in ["positive", "negative", "neutral"]}
            topics[topic] = {"label": max(mean, key=mean.get),
                             "score": round(mean["positive"] - mean["negative"], 4), "mentions": len(probabilities)}
        return topics

    # measures of an article from its mentions and their probabilities
    def article_measures(self, found: list[tuple[str, str, str]], probabilities: list[dict[str, float]]) -> dict:
        topics = self.topic_labels([(topic, p) for (_, _, topic), p in zip(found, probabilities)])
        scores = [t["score"] for t in topics.values() if t["score"] is not None]
        diffs = [p["positive"] - p["negative"] for p in probabilities]
        return {
            **calculate_net_sentiment_measures([t["label"] for t in topics.values()]),
            "topic_mean": sum(scores) / len(scores) if scores else math.nan,
            "mention_mean": sum(diffs) / len(diffs) if diffs else math.nan,
            "topics": json.dumps(topics),
        }

    def score(self, articles: list[dict]) -> pd.DataFrame:
        if self.absa is None:
            # the sentences are short, 256 tokens fit a sentence with the aspect
            self.absa = Classifier(self.model_name, self.batch_size, max_length=256)
        found = [mentions(first_words(a["text"], self.max_words)) for a in articles]
        # all mentions of the articles are classified at once
        sentences = [sentence for f in found for sentence, _, _ in f]
        terms = [term for f in found for _, term, _ in f]
        probabilities = self.absa.probabilities(sentences, terms)

        rows = []
        start = 0
        for f in found:
            rows.append(self.article_measures(f, probabilities[start: start + len(f)]))
            start += len(f)
        return pd.DataFrame(rows, columns=[*self.measures, "topics"])


# the text is split into chunks of 500 tokens with 50 tokens overlap (as in the relevance filters), every chunk is
# classified with the name of every household topic as the aspect (e.g. "labour market"), without searching for terms,
# the parts of an article are its (chunk, topic) pairs, measures as in the bert models (see part_measures): mean,
# net_share and balance of the pairs, weighted by the tokens of the chunk
# the sentiment of every topic is saved as <topic>_mean, its mean over the chunks weighted by their tokens
class AbsaTopicNameModel(SentimentModel):
    def __init__(self, model_name: str = "yangheng/deberta-v3-base-absa-v1.1", max_words: int = 700,
                 batch_size: int = 64) -> None:
        super().__init__("absa_topic_names", False, ["mean", "net_share", "balance"])
        self.model_name = model_name
        self.max_words = max_words  # the same text as for the llm
        self.batch_size = batch_size
        self.aspects = [topic.replace("_", " ") for topic in household_topics]

        self.absa = None

    # measures of an article from the probabilities of its pairs and the tokens of their chunks
    def article_measures(self, probabilities: list[dict[str, float]], weights: list[int]) -> dict[str, float]:
        measures = part_measures(probabilities, weights)
        # the pairs go chunk by chunk through the topics, so every len(topics)-th pair is of the same topic
        for k, topic in enumerate(household_topics):
            topic_measures = part_measures(probabilities[k::len(self.aspects)], weights[k::len(self.aspects)])
            measures[f"{topic}_mean"] = topic_measures["mean"]
        return measures

    def score(self, articles: list[dict]) -> pd.DataFrame:
        if self.absa is None:
            # 512 tokens fit a chunk of 500 tokens with the aspect and the special tokens
            self.absa = Classifier(self.model_name, self.batch_size, max_length=512)
        chunks = []
        tokens = []
        for article in articles:
            article_chunks, num_of_tokens = split_into_chunks(first_words(article["text"], self.max_words),
                                                              self.absa.tokenizer, max_tokens=500, stride=50)
            chunks.append([c for c in article_chunks if c.strip()])
            tokens.append([n for c, n in zip(article_chunks, num_of_tokens) if c.strip()])
        # all pairs of the articles are classified at once
        texts = [chunk for article_chunks in chunks for chunk in article_chunks for _ in self.aspects]
        aspects = [aspect for article_chunks in chunks for _ in article_chunks for aspect in self.aspects]
        probabilities = self.absa.probabilities(texts, aspects)

        rows = []
        start = 0
        for article_tokens in tokens:
            n = len(article_tokens) * len(self.aspects)
            weights = [t for t in article_tokens for _ in self.aspects]
            rows.append(self.article_measures(probabilities[start: start + n], weights))
            start += n
        return pd.DataFrame(rows, columns=[*self.measures, *[f"{topic}_mean" for topic in household_topics]])
