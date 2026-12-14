import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from sklearn.decomposition import PCA

from cci_models.CCIModel import CCIModel
from cci_models.linear_regression import partialled_ridge, standardization
from common.news_index import embedding_prefix, llm_topics, release_window

# one hot categories of a topic in the kernel, all categories, so that every two different labels are equally far
# apart
topic_labels = ["positive", "negative", "neutral", "not_relevant"]


class KernelModel(CCIModel):
    """
    Kernel distribution regression of the cci on the articles of the release window, the randomized distribution
    regression (rdr) of Adsuara, Perez-Suay, Munoz-Mari, Mateo-Sanchis, Piles & Camps-Valls (2020) with the mean
    embedding ridge regression of Szabo, Sriperumbudur, Poczos & Gretton (2016). Every article is a vector of its
    standardized score and, when the dataset has them and use_topic_labels is set, the one hot llm or absa topic labels
    with all categories. On the article embeddings (label "embedding" of load_scores) the article vector is the first
    pca_components principal components of its embedding, z-scored per dimension (mean and std of the fit) before the
    pca fitted on the articles of the fit, as in the deepset model. The vector is mapped to random fourier features of a gaussian kernel as sin and cos pairs
    (bandwidth by the median heuristic). The mean of the features over the window is its kernel mean embedding. The
    publication shares of the window (when use_publications is set, one hot publication without the first publication)
    are aggregated features, they are concatenated with the embedding as a separate block, as the sources of the
    multisource distribution regression of Adsuara et al. The cci is regressed on the embedding, its lags and the cci
    lags by a ridge regression, where the cci lags are not penalized (they are partialled out of the cci and the
    standardized embedding, frisch-waugh-lovell).

    autoreg_lags:
        number of lagged cci
    news_index_lags:
        number of lagged window embeddings
    news_index_live:
        if the embedding of the current window is used
    use_topic_labels:
        if the one hot topic labels are used in the kernel (llm and absa datasets), without them only the
        score is in the kernel, as for the other sentiment models
    use_publications:
        if the one hot publications are used, their means are the shares of the publications in the window
    n_features:
        number of random frequencies, every frequency gives a sin and a cos feature, so the embedding has
        2 * n_features values
    penalty:
        strength of the ridge penalty (alpha of sklearn Ridge, ||y - Xw||^2 + penalty * ||w||^2), the news regressors
        are standardized, so it has no unit, its effect is relative to the number of fitted months
    pca_components:
        number of principal components of the article embeddings in the kernel, only for the embedding datasets
    """
    def __init__(self, autoreg_lags: int, news_index_lags: int, news_index_live: bool, use_topic_labels: bool,
                 use_publications: bool, n_features: int, penalty: float, bandwidth_multiplier: float = 1.0,
                 topic_weight: float = 1.0, standardize_news: bool = True,
                 standardize_publications: bool = True, pca_components: int | None = None) -> None:
        self.autoreg_lags = autoreg_lags
        self.news_index_lags = news_index_lags
        self.news_index_live = news_index_live
        self.use_topic_labels = use_topic_labels
        self.use_publications = use_publications
        self.n_features = n_features
        self.penalty = penalty
        self.bandwidth_multiplier = bandwidth_multiplier
        self.topic_weight = topic_weight
        self.standardize_news = standardize_news
        self.standardize_publications = standardize_publications
        self.pca_components = pca_components
        self.median_sample = 2000  # articles of the fit used for the median heuristic of the bandwidth
        self.seed = 42
        self.score_scale = None  # mean and std of the article scores of the fit
        self.embedding_columns = None  # embedding columns of an embedding dataset, empty for the sentiment datasets
        self.embedding_scale = None  # mean and std of every embedding dimension of the fit
        self.pca = None  # pca of the z-scored embeddings of the fit
        self.frequencies = None  # random fourier features of the article vector x: cos(x @ frequencies), sin(...)
        self.label_columns = None  # llm or absa labels present in the fitted data, used in the kernel
        self.publications = None  # publications with a one hot column, the first publication of the fit is left out
        self.embeddings = None  # mean embedding of every window of the fit, months x features
        self.cci = None
        self.month = None  # predicted month, the one after the last fitted cci
        self.ar_columns = None
        self.news_columns = None
        self.news_scale = None  # mean and std of the news regressors in the fitted months
        self.ar_coefficients = None  # constant and the cci lags
        self.news_coefficients = None

    def __str__(self) -> str:
        name = (f"kernel_ar{self.autoreg_lags}_ni{self.news_index_lags}_nil{self.news_index_live}"
                f"_labels{self.use_topic_labels}_pub{self.use_publications}_d{self.n_features}_pen{self.penalty}")
        if self.bandwidth_multiplier != 1.0:
            name += f"_bw{self.bandwidth_multiplier}"
        if self.use_topic_labels and self.topic_weight != 1.0:
            name += f"_topicweight{self.topic_weight}"
        if not self.standardize_news:
            name += "_rawrff"
        if self.use_publications and not self.standardize_publications:
            name += "_rawpub"
        if self.pca_components is not None:
            name += f"_pca{self.pca_components}"
        return name

    # vector of every article in the kernel: standardized score and one hot labels (or the principal components of its
    # z-scored embedding), articles x dimensions
    def article_vectors(self, scores: pd.DataFrame) -> np.ndarray:
        if self.embedding_columns:
            vectors = scores[self.embedding_columns].to_numpy(dtype=np.float32)
            return self.pca.transform((vectors - self.embedding_scale[0]) / self.embedding_scale[1])
        columns = [((scores["score"] - self.score_scale[0]) / self.score_scale[1]).to_numpy()]
        for topic in [t for t in llm_topics if t in self.label_columns]:
            for label in topic_labels:
                columns.append(self.topic_weight * (scores[topic] == label).astype(float).to_numpy())
        return np.column_stack(columns)

    # cos and sin random fourier features of every article
    def article_features(self, scores: pd.DataFrame) -> pd.DataFrame:
        projection = self.article_vectors(scores) @ self.frequencies
        values = np.column_stack([np.cos(projection), np.sin(projection)]) * np.sqrt(1 / self.n_features)
        columns = [f"rff_cos{i}" for i in range(self.n_features)]
        columns += [f"rff_sin{i}" for i in range(self.n_features)]
        return pd.DataFrame(values, columns=columns, index=scores.index)

    def window_embeddings(self, scores: pd.DataFrame, windows: pd.PeriodIndex) -> pd.DataFrame:
        totals = windows.value_counts()
        embeddings = self.article_features(scores).groupby(windows).mean()
        if self.publications:
            shares = scores.groupby([windows, scores["publication"]]).size().unstack(fill_value=0)
            shares = shares.reindex(index=embeddings.index, columns=self.publications, fill_value=0).div(
                totals.reindex(embeddings.index), axis=0)
            shares = shares.add_prefix("publication_")
            embeddings = pd.concat([embeddings, shares], axis=1)
        return embeddings

    # cci, its lags and the window embeddings with their lags of every month from the first window to last_month
    def regression_data(self, embeddings: pd.DataFrame, cci: pd.Series, last_month: pd.Period) -> pd.DataFrame:
        months = pd.period_range(embeddings.index.min(), last_month, freq="M")
        embeddings = embeddings.reindex(months)
        cci = cci.reindex(months)
        parts = [cci.rename("AR").to_frame()]
        parts += [cci.shift(k).rename(f"AR_lag{k}").to_frame() for k in range(1, self.autoreg_lags + 1)]
        if self.news_index_live:
            parts.append(embeddings)
        parts += [embeddings.shift(k).add_suffix(f"_lag{k}") for k in range(1, self.news_index_lags + 1)]
        return pd.concat(parts, axis=1)

    def fit(self, scores: pd.DataFrame, cci: pd.Series, releases: dict) -> None:
        rng = np.random.default_rng(self.seed)
        windows = release_window(scores["date"], releases)
        self.embedding_columns = [c for c in scores.columns if c.startswith(embedding_prefix)]
        self.label_columns = []
        if self.embedding_columns:
            if self.pca_components is None:
                raise ValueError("pca_components is needed for the article embeddings")
            # z-score and pca of the embeddings of all articles of the fit
            vectors = scores[self.embedding_columns].to_numpy(dtype=np.float32)
            self.embedding_scale = standardization(vectors)
            self.pca = PCA(n_components=self.pca_components, random_state=0)
            self.pca.fit((vectors - self.embedding_scale[0]) / self.embedding_scale[1])
        else:
            self.score_scale = standardization(scores["score"])
            if self.use_topic_labels:
                self.label_columns = [c for c in scores.columns if c not in ["date", "publication", "score"]]
        self.publications = []
        if self.use_publications:
            self.publications = sorted(scores["publication"].unique())[1:]

        # gaussian kernel bandwidth by the median heuristic, median euclidean distance between the article vectors
        vectors = self.article_vectors(scores)
        sample = vectors[rng.choice(len(vectors), min(len(vectors), self.median_sample), replace=False)]
        distances = pdist(sample)
        bandwidth = np.median(distances) if len(distances) else 0
        if bandwidth == 0:
            positive_distances = distances[distances > 0]
            bandwidth = np.median(positive_distances) if len(positive_distances) else 1.0
        bandwidth *= self.bandwidth_multiplier
        self.frequencies = rng.normal(0, 1 / bandwidth, (vectors.shape[1], self.n_features))

        # kernel mean embedding of every window
        self.embeddings = self.window_embeddings(scores, windows)
        self.cci = cci
        self.month = cci.index.max() + 1

        data = self.regression_data(self.embeddings, cci, cci.index.max())
        self.ar_columns = [f"AR_lag{k}" for k in range(1, self.autoreg_lags + 1)]
        self.news_columns = [c for c in data.columns if c not in ["AR", *self.ar_columns]]
        data = data.dropna()
        y = data["AR"].to_numpy()
        x = np.column_stack([np.ones(len(data)), data[self.ar_columns].to_numpy()])

        # standardized news regressors, constant ones keep std 1
        z = data[self.news_columns]
        mean, std = standardization(z)
        publication_columns = z.columns.str.startswith("publication_")
        if not self.standardize_news:
            std.loc[~publication_columns] = 1.0
        if not self.standardize_publications:
            std.loc[publication_columns] = 1.0
        self.news_scale = (mean, std)
        z = ((z - self.news_scale[0]) / self.news_scale[1]).to_numpy()

        # ridge only on the news regressors, the cci lags are not penalized
        self.ar_coefficients, self.news_coefficients = partialled_ridge(x, z, y, self.penalty)

    # prediction of the month after the last fitted cci from the articles of its release window, nan if the window
    # has no articles or a lag is missing
    def predict(self, scores: pd.DataFrame) -> float:
        embeddings = self.embeddings
        if self.news_index_live:
            if len(scores) == 0:
                return np.nan
            windows = pd.PeriodIndex([self.month] * len(scores), freq="M")
            embedding = self.window_embeddings(scores, windows)
            embeddings = pd.concat([embeddings, embedding])
        row = self.regression_data(embeddings, self.cci, self.month).loc[self.month]
        if row[self.ar_columns + self.news_columns].isna().any():
            return np.nan
        x = np.concatenate([[1.0], row[self.ar_columns].to_numpy(dtype=float)])
        z = ((row[self.news_columns] - self.news_scale[0]) / self.news_scale[1]).to_numpy(dtype=float)
        return float(x @ self.ar_coefficients + z @ self.news_coefficients)
