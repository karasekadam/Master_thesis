import numpy as np
import pandas as pd

from cci_models.CCIModel import CCIModel
from cci_models.linear_regression import partialled_ridge, standardization
from common.news_index import fixed_effect_index, mean_index, release_window


aggregations = ["fixed_effects", "mean"]


class RegressionModel(CCIModel):
    """
    The regression model for cci prediction predicts the CCI based on linear regression which can be setup to have
    autoregressive part, lagging news index parts and the current month news index. The model runs in two modes: mean
    and fixed effects. Mean takes just the average of sentiment rates for all articles in the month, fixed_effects
    adjusts the sentiment rates by the average for the month and the effect of publisher (publisher which gets rated
    more positive than average is reduced and vice versa).
    Implemented based on Shapiro, Sudhof & Wilson (2020).

    autoreg_lags:
        number of lagged cci
    news_index_lags:
        number of lagged news index
    news_index_live:
        if the current news index is used
    aggregation:
        Which aggregation method to use
    penalty:
        strength of the ridge penalty (||y - Xw||^2 + penalty * ||w||^2), 0 is the ols of the
        paper, the constant is never penalized
    penalize_autoreg:
        if the cci lags are penalized too, then all regressors are standardized before the ridge, otherwise only the
        news index terms are penalized and the cci lags are free
    sources:
        None for one sentiment dataset, otherwise the names of the sentiment datasets in the source column of the
        scores (load_sources), every source has its own news index NI_<source> with its own lags and publication effects

    """
    def __init__(self, autoreg_lags: int, news_index_lags: int, news_index_live: bool, aggregation: str,
                 penalty: float = 0.0, penalize_autoreg: bool = False, sources: list[str] | None = None) -> None:
        if aggregation not in aggregations:
            raise ValueError(f"unknown aggregation {aggregation}, expected one of {aggregations}")
        self.autoreg_lags = autoreg_lags
        self.news_index_lags = news_index_lags
        self.news_index_live = news_index_live
        self.sources = sources
        self.ni_columns = ["NI"] if sources is None else [f"NI_{source}" for source in sources]
        self.x = [f"AR_lag{k}" for k in range(1, autoreg_lags + 1)]
        self.x += [f"{ni}_lag{k}" for ni in self.ni_columns for k in range(1, news_index_lags + 1)]
        if news_index_live:
            self.x = [*self.ni_columns, *self.x]
        self.aggregation = aggregation
        self.penalty = penalty
        self.penalize_autoreg = penalize_autoreg
        self.min_articles = 5 # TODO check if needed and maybe just change to warning
        self.scale = None  # mean and std of every news index of the fitted months
        self.coefficients = None  # const and coefficients of the regressors on their original scale
        self.data = None  # regression data of the fitted months
        self.publication_effects = {}  # news index column -> publication effects of the fixed effects aggregation
        self.month = None  # month predicted by predict, the one after the last fitted cci

    # the penalty is in the name only when used, so the names of the ols runs stay the same as in the saved backtests
    def __str__(self) -> str:
        name = (f"regression_ar{self.autoreg_lags}_ni{self.news_index_lags}_nil{self.news_index_live}_{self.aggregation}"
                f"_min{self.min_articles}")
        if self.penalty > 0:
            name += f"_pen{self.penalty}_penar{self.penalize_autoreg}"
        return name

    # articles of the news index column, all articles for one dataset
    def source_scores(self, scores: pd.DataFrame, ni_column: str) -> pd.DataFrame:
        if self.sources is None:
            return scores
        return scores[scores["source"] == self.sources[self.ni_columns.index(ni_column)]]

    # news index of every source in every release window from the article scores, months x news index columns, fixed
    # effects also store the publication effects of every source
    def news_index(self, scores: pd.DataFrame, releases: dict) -> pd.DataFrame:
        indices = {}
        for ni_column in self.ni_columns:
            source = self.source_scores(scores, ni_column)
            windows = release_window(source["date"], releases)
            if self.aggregation == "fixed_effects":
                indices[ni_column], self.publication_effects[ni_column] = fixed_effect_index(source, windows,
                                                                                             self.min_articles)
            else:
                indices[ni_column] = mean_index(source, windows, self.min_articles)
        return pd.DataFrame(indices)

    def regression_data(self, cci: pd.Series, ni: pd.DataFrame) -> pd.DataFrame:
        months = pd.period_range(ni.index.min(), ni.index.max(), freq="M")
        ni = (ni - self.scale[0]) / self.scale[1]
        df = pd.concat([cci.rename("AR"), ni], axis=1)
        df = df.reindex(months)
        for k in range(1, self.autoreg_lags + 1):
            df[f"AR_lag{k}"] = df["AR"].shift(k)
        for ni_column in self.ni_columns:
            for k in range(1, self.news_index_lags + 1):
                df[f"{ni_column}_lag{k}"] = df[ni_column].shift(k)
        return df

    def fit(self, scores: pd.DataFrame, cci: pd.Series, releases: dict) -> None:
        ni = self.news_index(scores, releases)
        self.scale = standardization(ni)
        self.data = self.regression_data(cci, ni)
        self.month = cci.index.max() + 1
        data = self.data[["AR", *self.x]].dropna()
        if self.penalize_autoreg:
            self.coefficients = self.ridge_all(data)
        else:
            self.coefficients = self.ridge_news(data)

    # ridge on all regressors standardized by their mean and std of the fitted months, only the constant is not
    # penalized, the coefficients are scaled back to the original regressors
    def ridge_all(self, data: pd.DataFrame) -> pd.Series:
        mean, std = standardization(data[self.x])
        z = ((data[self.x] - mean) / std).to_numpy()
        const, coefficients = partialled_ridge(np.ones((len(data), 1)), z, data["AR"].to_numpy(), self.penalty)

        coefficients = pd.Series(coefficients, index=self.x) / std
        const = const[0] - (coefficients * mean).sum()
        return pd.concat([pd.Series({"const": const}), coefficients])

    # ridge only on the news index terms, the constant and the cci lags are not penalized, with penalty 0 the ols
    def ridge_news(self, data: pd.DataFrame) -> pd.Series:
        ar_columns = [c for c in self.x if c.startswith("AR_lag")]
        news_columns = [c for c in self.x if not c.startswith("AR_lag")]
        x = np.column_stack([np.ones(len(data)), data[ar_columns].to_numpy()])
        ar, news = partialled_ridge(x, data[news_columns].to_numpy(), data["AR"].to_numpy(), self.penalty)
        return pd.Series([*ar, *news], index=["const", *ar_columns, *news_columns])

    # prediction of the month after the last fitted cci from the articles of its release window, the lags are taken
    # from the fit, articles of publications unseen in the fit get publication effect 0, nan if a regressor is missing
    # or a source has too few articles
    def predict(self, scores: pd.DataFrame) -> float:
        row = {}
        for ni_column in self.ni_columns:
            source = self.source_scores(scores, ni_column)
            if len(source) < self.min_articles:
                return np.nan
            score = source["score"]
            if self.aggregation == "fixed_effects":
                score = score - source["publication"].map(self.publication_effects[ni_column]).fillna(0)
            row[ni_column] = (score.mean() - self.scale[0][ni_column]) / self.scale[1][ni_column]
            for k in range(1, self.news_index_lags + 1):
                row[f"{ni_column}_lag{k}"] = self.data[ni_column].get(self.month - k, np.nan)
        for k in range(1, self.autoreg_lags + 1):
            row[f"AR_lag{k}"] = self.data["AR"].get(self.month - k, np.nan)
        row = pd.Series(row)[self.x]
        if row.isna().any():
            return np.nan
        predicted = self.coefficients["const"] + (row * self.coefficients[self.x]).sum()
        return float(predicted)
