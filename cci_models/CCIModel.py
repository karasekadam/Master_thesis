from abc import ABC, abstractmethod

import pandas as pd

# common interface of the consumer confidence models, so that they can be compared on the same months
# scores is a table with one row per article: date, publication and score (the chosen label of a sentiment model)
# cci is the monthly survey value indexed by month (pd.Period), releases maps a month to its release day
# predict() gets only the articles of the release window of the month after the last fitted cci and returns the
# predicted cci level of that month
# str() is the name of the model with its parameters, used in the output files


# abstract class of the cci models
class CCIModel(ABC):
    @abstractmethod
    def fit(self, scores: pd.DataFrame, cci: pd.Series, releases: dict) -> None:
        pass

    @abstractmethod
    def predict(self, scores: pd.DataFrame) -> float:
        pass

    @abstractmethod
    def __str__(self) -> str:
        pass
