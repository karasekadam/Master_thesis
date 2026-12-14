import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor

from cci_models.CCIModel import CCIModel
from cci_models.linear_regression import ols, partialled_ridge, standardization
from common.news_index import embedding_prefix, fixed_effect_index, release_window, topic_feature_columns


# uses calendar months so a missing observation does not shift the meaning of a lag
def autoreg_data(cci: pd.Series, lags: int) -> pd.DataFrame:
    months = pd.period_range(cci.index.min(), cci.index.max(), freq="M")
    data = cci.reindex(months).to_frame("cci")
    data["constant"] = 1.0
    for lag in range(1, lags + 1):
        data[f"lag{lag}"] = data["cci"].shift(lag)
    return data.dropna()


# one-step errors of the autoregression, refitted before each calibration release
def calibration_errors(data: pd.DataFrame, calibration: pd.PeriodIndex) -> np.ndarray:
    x = data.drop(columns="cci").to_numpy()
    y = data["cci"].to_numpy()
    errors = []
    for i in data.index.get_indexer(calibration):
        coefficients = ols(x[:i], y[:i])
        errors.append(y[i] - x[i] @ coefficients)
    return np.array(errors)


# random forest on article features with mean pooling of the article predictions (Halloran et al., 2019), the mean
# prediction of a release window is its news index, one forest gives the index of the current and the lagged windows
# the prediction is an autoregression of the cci (fitted on all months of the fit) corrected by a ridge regression of its
# one-step errors on the standardized news index and its news_index_lags lags
# the ridge is fitted on the last calibration_months months of the fit, the forest only on the months before them and
# before their lags, so every index in the ridge and in the prediction is from articles the forest was not trained on
# penalty is the strength of the ridge penalty on the index and its lags
# use_publications adjusts the article scores by the publication fixed effects of the forest training articles,
# publications unseen in those articles get effect 0
# max_features is the share of the features tried at every split (max_features of sklearn)
# pca_components is the number of principal components of the article embeddings used as the article features (z-score
# per dimension and pca fitted on the forest training articles), none uses all embedding dimensions
# the forest targets are residuals of an autoregression fitted only on the forest training months
# the trees are fitted and predicted in parallel on all cpu cores
class RandomForestModel(CCIModel):
    def __init__(self, autoreg_lags: int = 0, use_topic_labels: bool = False, n_estimators: int = 100,
                 max_depth: int | None = 4, min_samples_leaf: int = 10, seed: int = 0,
                 news_index_lags: int = 3, use_publications: bool = False, max_features: float = 1.0,
                 pca_components: int | None = None, calibration_months: int = 24, penalty: float = 10) -> None:
        if autoreg_lags < 0:
            raise ValueError("autoreg_lags must be nonnegative")
        if news_index_lags < 0:
            raise ValueError("news_index_lags must be nonnegative")
        if calibration_months < 1:
            raise ValueError("calibration_months must be positive")
        self.autoreg_lags = autoreg_lags
        self.news_index_lags = news_index_lags
        self.use_topic_labels = use_topic_labels
        self.use_publications = use_publications
        self.pca_components = pca_components
        self.calibration_months = calibration_months
        self.penalty = penalty
        self.forest = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth,
                                            min_samples_leaf=min_samples_leaf, max_features=max_features,
                                            random_state=seed, n_jobs=-1)
        self.publication_effects = None  # publication fixed effects of the fit, only with use_publications
        self.fitted = False
        self.embedding_columns = []
        self.embedding_scale = None  # mean and std of every embedding dimension of the fit, only with pca_components
        self.pca = None  # pca of the z-scored embeddings of the fit, only with pca_components
        self.label_columns = []
        self.ar_coefficients = None
        self.cci = None
        self.month = None
        self.releases = None
        self.news_index = None  # forest index of the windows the forest was not trained on
        self.index_scale = None  # mean and std of the index and its lags in the calibration months
        self.index_coefficients = None  # ridge coefficients of the index and its lags

    # the forest always uses the current news index
    def __str__(self) -> str:
        name = (f"random_forest_ar{self.autoreg_lags}_ni{self.news_index_lags}_nilTrue_labels{self.use_topic_labels}"
                f"_trees{self.forest.n_estimators}_depth{self.forest.max_depth}"
                f"_leaf{self.forest.min_samples_leaf}_seed{self.forest.random_state}"
                f"_cal{self.calibration_months}_pen{self.penalty}")
        if self.use_publications:
            name += "_pubTrue"
        if self.forest.max_features != 1.0:
            name += f"_maxfeat{self.forest.max_features}"
        if self.pca_components is not None:
            name += f"_pca{self.pca_components}"
        return name

    # article scores minus the publication effect of their publication
    def adjusted_scores(self, scores: pd.DataFrame) -> pd.DataFrame:
        effects = scores["publication"].map(self.publication_effects).fillna(0)
        return scores.assign(score=scores["score"] - effects)

    # news index of every window, the mean forest prediction of its articles
    def forest_index(self, scores: pd.DataFrame, windows: pd.Series) -> pd.Series:
        if self.use_publications:
            scores = self.adjusted_scores(scores)
        predictions = pd.Series(self.forest.predict(self.features(scores)), index=scores.index)
        return predictions.groupby(windows).mean()

    # news index of the months and its lags, each lag looks up an exact calendar month
    def index_regressors(self, news_index: pd.Series, months: pd.PeriodIndex) -> np.ndarray:
        columns = [news_index.reindex(months - lag).to_numpy() for lag in range(self.news_index_lags + 1)]
        return np.column_stack(columns)

    def features(self, scores: pd.DataFrame) -> np.ndarray:
        if self.embedding_columns:
            vectors = scores[self.embedding_columns].to_numpy(dtype=np.float32)
            if self.pca is not None:
                vectors = self.pca.transform((vectors - self.embedding_scale[0]) / self.embedding_scale[1])
            return vectors.astype(np.float32)
        columns = [scores["score"]]
        columns.extend(topic_feature_columns(scores, self.label_columns))
        return np.column_stack(columns).astype(np.float32)

    def fit(self, scores: pd.DataFrame, cci: pd.Series, releases: dict) -> None:
        self.fitted = False
        self.ar_coefficients = None
        if scores.empty or cci.empty:
            return
        self.month = cci.index.max() + 1
        self.releases = releases

        # only the months since the first release window with news, the same months as in the other models
        windows = release_window(scores["date"], releases)
        cci = cci[cci.index >= windows.min()]
        if cci.empty:
            return
        data = autoreg_data(cci, self.autoreg_lags)
        if len(data) <= self.calibration_months:
            return

        # hold out the calibration windows and every lag needed to construct their news regressors
        calibration = data.index[-self.calibration_months:]
        first_index_month = calibration[0] - self.news_index_lags
        history = data[(data.index < first_index_month) & data.index.isin(windows)]
        unseen = (windows >= first_index_month) & (windows < self.month)
        if history.empty or not unseen.any():
            return

        x = history.drop(columns="cci").to_numpy()
        y = history["cci"].to_numpy()
        targets = history["cci"] - x @ ols(x, y)
        training = windows.isin(history.index)
        train = scores[training].assign(month=windows[training])
        train["target"] = train["month"].map(targets)
        if self.use_publications:
            if "score" not in scores:
                raise ValueError("use_publications requires article sentiment scores")
            _, self.publication_effects = fixed_effect_index(train, train["month"], min_articles=1)
            train = self.adjusted_scores(train)

        self.embedding_columns = [column for column in train.columns if column.startswith(embedding_prefix)]
        self.label_columns = train.columns.tolist() if self.use_topic_labels and not self.embedding_columns else []
        self.pca = None
        if self.embedding_columns and self.pca_components is not None:
            vectors = train[self.embedding_columns].to_numpy(dtype=np.float32)
            self.embedding_scale = standardization(vectors)
            self.pca = PCA(n_components=self.pca_components, random_state=0)
            self.pca.fit((vectors - self.embedding_scale[0]) / self.embedding_scale[1])
        articles_per_month = train.groupby("month")["target"].transform("size")
        self.forest.fit(self.features(train), train["target"], sample_weight=1 / articles_per_month)

        # calibrate the correction on forecast errors from the same expanding window as the backtest
        self.news_index = self.forest_index(scores[unseen], windows[unseen])
        z = self.index_regressors(self.news_index, calibration)
        valid = np.isfinite(z).all(axis=1)
        if not valid.any():
            return
        z = z[valid]
        residuals = calibration_errors(data, calibration[valid])
        self.index_scale = standardization(z)
        z = (z - self.index_scale[0]) / self.index_scale[1]
        # the constant is only for the ridge, it is the mean residual of the calibration months, not an effect of the news
        _, self.index_coefficients = partialled_ridge(np.ones((len(z), 1)), z, residuals, self.penalty)

        # the final autoregression can use all survey values available before the forecast
        self.cci = cci
        self.ar_coefficients = ols(data.drop(columns="cci").to_numpy(), data["cci"].to_numpy())
        self.fitted = True

    def predict(self, scores: pd.DataFrame) -> float:
        if scores.empty or not self.fitted:
            return np.nan

        windows = release_window(scores["date"], self.releases)
        if not (windows == self.month).all():
            return np.nan
        news_index = pd.concat([self.news_index, self.forest_index(scores, windows)])
        z = self.index_regressors(news_index, pd.PeriodIndex([self.month], freq="M"))[0]
        z = (z - self.index_scale[0]) / self.index_scale[1]

        lags = [self.cci.get(self.month - lag, np.nan) for lag in range(1, self.autoreg_lags + 1)]
        return float(self.ar_coefficients @ np.array([1.0, *lags]) + z @ self.index_coefficients)
