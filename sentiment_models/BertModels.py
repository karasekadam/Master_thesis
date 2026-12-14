import pandas as pd

from common.text_cleaning import sentence_end, split_into_chunks
from sentiment_models.Classifier import Classifier
from sentiment_models.SentimentModel import SentimentModel
from sentiment_models.sentiment_measures import part_measures

# pre-trained bert-like classifiers with positive and negative (and neutral) labels, an article is split into parts
# (sentences or chunks of 500 tokens with 50 tokens overlap, as in the relevance filters), every part is classified


# measures of an article (see part_measures): mean, net_share and balance of its parts, weighted by their lengths (words
# of a sentence, tokens of a chunk)
# split is "sentences" or "chunks"
class SentenceClassifierModel(SentimentModel):
    def __init__(self, name: str, model_name: str, split: str, batch_size: int = 32) -> None:
        super().__init__(name, False, ["mean", "net_share", "balance"])
        self.model_name = model_name
        self.split = split
        self.batch_size = batch_size

        self.classifier = None

    # parts of the text and their weights in the mean
    def split_text(self, text: str) -> tuple[list[str], list[int]]:
        if self.split == "sentences":
            parts = [s for s in sentence_end.split(text) if s.strip()]
            weights = [len(s.split()) for s in parts]
        else:
            chunks, num_of_tokens = split_into_chunks(text, self.classifier.tokenizer, max_tokens=500, stride=50)
            parts = [c for c in chunks if c.strip()]
            weights = [n for c, n in zip(chunks, num_of_tokens) if c.strip()]
        return parts, weights

    def article_measures(self, text: str) -> dict[str, float]:
        parts, weights = self.split_text(text)
        return part_measures(self.classifier.probabilities(parts), weights)

    def score(self, articles: list[dict]) -> pd.DataFrame:
        if self.classifier is None:
            self.classifier = Classifier(self.model_name, self.batch_size)
        return pd.DataFrame([self.article_measures(a["text"]) for a in articles], columns=self.measures)


# finbert (araci 2019), bert-base fine-tuned on financial news sentences, so it classifies sentences
class FinBertModel(SentenceClassifierModel):
    def __init__(self, model_name: str = "ProsusAI/finbert", batch_size: int = 32) -> None:
        super().__init__("finbert", model_name, "sentences", batch_size)


# roberta-large of hartmann, heitmann, schamp & netzer (2021) "the power of brand selfies", fine-tuned on 5,304
# hand labelled social media posts with negative / neutral / positive labels, classifies chunks
class RobertaModel(SentenceClassifierModel):
    def __init__(self, model_name: str = "j-hartmann/sentiment-roberta-large-english-3-classes",
                 batch_size: int = 32) -> None:
        super().__init__("roberta_hartmann", model_name, "chunks", batch_size)


# siebert of hartmann, heitmann, siebert & schamp (2023) "more than a feeling", roberta-large fine-tuned on 15
# english sentiment datasets (reviews, tweets, ...), it has no neutral class, so net_share = balance, classifies
# chunks, the authors apply it to whole texts truncated to 512 tokens
class SiebertModel(SentenceClassifierModel):
    def __init__(self, model_name: str = "siebert/sentiment-roberta-large-english", batch_size: int = 32) -> None:
        super().__init__("siebert", model_name, "chunks", batch_size)
