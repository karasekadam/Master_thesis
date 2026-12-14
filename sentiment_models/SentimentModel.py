from abc import ABC, abstractmethod

import pandas as pd

# common interface of the sentiment models, so that they can be compared on the same articles
# articles are records of news_data.article_record: id, date ("YYYY-MM-DD"), publication, title and the cleaned
# text, every model reads the same text
# score() returns a table with one row per article, the columns in measures are numeric article scores
# (higher = more positive, NaN = the model found nothing to score), every measure is evaluated as a separate
# variant, the other columns are details saved with the predictions (topic labels, raw answers, ...)


# abstract class of the sentiment models
class SentimentModel(ABC):
    def __init__(self, name: str, trainable: bool, measures: list[str]) -> None:
        self.name = name  # short label used in the output files
        # True: fit() learns from the training articles before scoring, False: pre-trained, every article is
        # scored once and the scores can be cached
        self.trainable = trainable
        self.measures = measures

    # learns from the training articles, only the texts are used, never any ratings
    def fit(self, articles: list[dict]) -> None:
        pass

    @abstractmethod
    def score(self, articles: list[dict]) -> pd.DataFrame:
        pass
