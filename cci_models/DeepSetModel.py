import copy

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA

from cci_models.CCIModel import CCIModel
from cci_models.DeepSetNetwork import DeepSetNetwork, poolings
from cci_models.linear_regression import standardization
from common.news_index import embedding_prefix, release_window, topic_feature_columns


class DeepSetModel(CCIModel):
    """
    Deep set (multiple instance learning) model for cci prediction based on Deng & Yiu (2022). The articles of a release
    window form a set, every article is encoded from its standardized score, when use_topic_labels is set and the
    dataset has them also from the llm or absa labels (sign and relevance of every topic) and when use_publications is
    set from a learned embedding of its publication. On the article embeddings (label "embedding" of load_scores) the
    article is encoded only from the first pca_components principal components of its embedding, z-scored per dimension
    (mean and std of the fit) before the pca fitted on the articles of the fit, the topic labels are not used, the
    publication embedding with use_publications. The encodings are pooled into a learned news index z of the window,
    which enters a linear regression with the autoregressive part and the lagged news index like in the regression
    model. The network is trained end to end on the cci level, several networks with different seeds are averaged. With
    warm_start, the networks of a fit start from the networks of the previous fit when it ended one month earlier (the
    next month of the backtest), otherwise they start from random weights.

    autoreg_lags:
        number of lagged cci
    news_index_lags:
        number of lagged learned news index
    news_index_live:
        if the learned news index of the current window is used
    pooling:
        "mean" (average of the article encodings), "weighted" (average weighted by a learned article importance) or
        "attention" (attention weights summing to one over the window)
    index_dim:
        dimension of the learned news index
    use_topic_labels:
        if the llm or absa topic labels are article features, without them only the score and the
        publication (see use_publications) are used, as for the other sentiment models
    use_publications:
        if the learned embedding of the publication of every article (4 values) is an article feature
    seeds:
        number of networks trained with different random seeds, their predictions are averaged
    warm_start:
        if the networks continue from the networks of the previous month, trained then without the minimum number of
        epochs (only the early stopping), the publications keep the embedding numbers of the first fit
    hidden_dim:
        number of neurons of the hidden layer of the article encoder phi
    encoding_dim:
        number of output neurons of phi, the dimension of the article encoding that is pooled over the window
    pca_components:
        number of principal components of the article embeddings used as the article features, only for the embedding
        datasets, with warm_start the z-score and the pca of the first fit are kept
    sources:
        None for one sentiment dataset, otherwise the names of the sentiment datasets in the source column of the
        scores (load_sources), every source has its own encoder giving its own learned news index with its own lags,
        its scores are standardized separately and a window is used only when every source has articles in it
    """
    def __init__(self, autoreg_lags: int, news_index_lags: int, news_index_live: bool, pooling: str,
                 index_dim: int, use_topic_labels: bool, use_publications: bool, seeds: int,
                 warm_start: bool, hidden_dim: int, encoding_dim: int, pca_components: int | None = None,
                 sources: list[str] | None = None) -> None:
        if pooling not in poolings:
            raise ValueError(f"unknown pooling {pooling}, expected one of {poolings}")
        self.autoreg_lags = autoreg_lags
        self.news_index_lags = news_index_lags
        self.news_index_live = news_index_live
        self.pooling = pooling
        self.index_dim = index_dim
        self.use_topic_labels = use_topic_labels
        self.use_publications = use_publications
        self.seeds = seeds
        self.warm_start = warm_start
        self.hidden_dim = hidden_dim
        self.encoding_dim = encoding_dim
        self.pca_components = pca_components
        self.sources = sources
        self.sample_size = 1024  # articles sampled from every window (of every source) in a training step
        self.batch_size = 32  # target months in a training step
        self.learning_rate = 0.008
        self.weight_decay = 0.001
        self.max_epochs = 300
        self.min_epochs = 5  # epochs before the early stopping starts, earlier weights are not kept
        self.patience = 15  # epochs without improvement of the validation loss before the training stops
        self.validation_months = 12  # last target months of the fit used for the early stopping
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.score_scale = None  # mean and std of the article scores of the fit, of every source with sources
        self.embedding_columns = None  # embedding columns of an embedding dataset, empty for the sentiment datasets
        self.embedding_scale = None  # mean and std of every embedding dimension of the fit
        self.pca = None  # pca of the z-scored embeddings of the fit
        self.cci_scale = None  # mean and std of the cci of the fit
        self.publications = None  # publication -> embedding number, 0 is left for unseen publications, empty without
        # use_publications
        self.label_columns = None  # llm or absa labels present in the fitted data, empty without use_topic_labels
        self.months = None  # months of the fit, the predicted month is the next one
        self.cci = None  # standardized cci of the months, tensor
        self.known = None  # if the months have news and cci
        self.networks = None  # trained networks, one per seed
        self.indexes = None  # learned news index of the months of every network

    def __str__(self) -> str:
        return (f"deepset_ar{self.autoreg_lags}_ni{self.news_index_lags}_nil{self.news_index_live}_{self.pooling}"
                f"_z{self.index_dim}_labels{self.use_topic_labels}_pub{self.use_publications}_seeds{self.seeds}"
                f"_warm{self.warm_start}_h{self.hidden_dim}_e{self.encoding_dim}"
                + (f"_pca{self.pca_components}" if self.pca_components is not None else ""))

    # standardized score, sign and relevance of every topic of every article (or the principal
    # components of its z-scored embedding) and the embedding number of its publication
    def features(self, scores: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
        if self.embedding_columns:
            vectors = scores[self.embedding_columns].to_numpy(dtype=np.float32)
            columns = [self.pca.transform((vectors - self.embedding_scale[0]) / self.embedding_scale[1])]
        elif self.sources is None:
            columns = [(scores["score"] - self.score_scale[0]) / self.score_scale[1]]
        else:
            means = scores["source"].map({s: scale[0] for s, scale in self.score_scale.items()})
            stds = scores["source"].map({s: scale[1] for s, scale in self.score_scale.items()})
            columns = [(scores["score"] - means) / stds]
        columns.extend(topic_feature_columns(scores, self.label_columns))
        features = torch.tensor(np.column_stack(columns), dtype=torch.float32, device=self.device)
        publications = scores["publication"].map(self.publications).fillna(0).astype(int).to_numpy()
        return features, torch.tensor(publications, device=self.device)

    # source number of every article (its position in sources), none for one sentiment dataset
    def article_sources(self, scores: pd.DataFrame) -> torch.Tensor | None:
        if self.sources is None:
            return None
        numbers = scores["source"].map({s: i for i, s in enumerate(self.sources)}).to_numpy()
        return torch.tensor(numbers, device=self.device)

    # regressors of rho for the target positions: z, its lags and the cci lags
    def regressors(self, z: torch.Tensor, cci: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        parts = [z[positions]] if self.news_index_live else []
        parts += [z[positions - k] for k in range(1, self.news_index_lags + 1)]
        parts += [cci[positions - k].unsqueeze(1) for k in range(1, self.autoreg_lags + 1)]
        return torch.cat(parts, dim=1)

    # positions of the months whose cci and all regressors are known
    def target_positions(self, has_news: np.ndarray, has_cci: np.ndarray) -> np.ndarray:
        positions = []
        for p in range(len(has_cci)):
            news = [p] if self.news_index_live else []
            news += [p - k for k in range(1, self.news_index_lags + 1)]
            cci = [p - k for k in range(1, self.autoreg_lags + 1)]
            if (has_cci[p] and all(q >= 0 and has_news[q] for q in news)
                    and all(q >= 0 and has_cci[q] for q in cci)):
                positions.append(p)
        return np.array(positions)

    # trains a network from random weights, or continues training the given network of the previous fit (warm start)
    # without the minimum number of epochs, bag_rows holds the rows of every window, one array per source
    def train_network(self, seed: int, features: torch.Tensor, publications: torch.Tensor,
                      sources: torch.Tensor | None, bags: torch.Tensor, bag_rows: dict[int, list[np.ndarray]],
                      train: torch.Tensor, validation: torch.Tensor,
                      network: DeepSetNetwork | None = None) -> DeepSetNetwork:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        min_epochs = self.min_epochs
        if network is None:
            n_sources = 1 if self.sources is None else len(self.sources)
            n_regressors = (self.index_dim * n_sources * (self.news_index_live + self.news_index_lags)
                            + self.autoreg_lags)
            network = DeepSetNetwork(features.shape[1], len(self.publications), self.pooling, self.hidden_dim,
                                     self.encoding_dim, self.index_dim, n_regressors, n_sources).to(self.device)
        else:
            min_epochs = 0
        optimizer = torch.optim.Adam(network.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        n_bags = len(self.months)
        news_offsets = ([0] if self.news_index_live else []) + list(range(1, self.news_index_lags + 1))
        best_loss, best_state, waited = np.inf, None, 0
        for epoch in range(self.max_epochs):
            # one step per batch of target months, z only from articles sampled in the windows the batch needs
            network.train()
            order = train[torch.tensor(rng.permutation(len(train)), device=self.device)]
            for batch in torch.split(order, self.batch_size):
                windows = {p - k for p in batch.tolist() for k in news_offsets}
                rows = np.concatenate([np.array([], dtype=int)] + [
                    rng.choice(r, min(len(r), self.sample_size), replace=False) for w in windows for r in bag_rows[w]])
                rows = torch.tensor(rows, device=self.device)
                z = network.news_index(features[rows], publications[rows], bags[rows], n_bags,
                                       None if sources is None else sources[rows])
                predicted = network.rho(self.regressors(z, self.cci, batch)).squeeze(1)
                loss = torch.mean((predicted - self.cci[batch]) ** 2)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            # no validation before the minimum number of epochs, its weights are not kept
            if epoch + 1 < min_epochs:
                continue
            network.eval()
            with torch.no_grad():
                z = network.news_index(features, publications, bags, n_bags, sources)
                predicted = network.rho(self.regressors(z, self.cci, validation)).squeeze(1)
                validation_loss = torch.mean((predicted - self.cci[validation]) ** 2).item()
            if validation_loss < best_loss:
                best_loss, best_state, waited = validation_loss, copy.deepcopy(network.state_dict()), 0
            else:
                waited += 1
                if waited >= self.patience:
                    break
        network.load_state_dict(best_state)
        network.eval()
        return network

    def fit(self, scores: pd.DataFrame, cci: pd.Series, releases: dict) -> None:
        windows = pd.PeriodIndex(release_window(scores["date"], releases))
        previous_months = self.months
        self.months = pd.period_range(windows.min(), cci.index.max(), freq="M")
        # warm start only from the fit of the previous month of the same backtest
        warm = (self.warm_start and self.networks is not None and previous_months[0] == self.months[0]
                and previous_months[-1] + 1 == self.months[-1])
        scores = scores[windows <= self.months[-1]].reset_index(drop=True)
        windows = windows[windows <= self.months[-1]]

        self.embedding_columns = [c for c in scores.columns if c.startswith(embedding_prefix)]
        self.label_columns = []
        if self.embedding_columns:
            if self.pca_components is None:
                raise ValueError("pca_components is needed for the article embeddings")
            # z-score and pca of the embeddings of the fit, kept from the first fit with the warm start
            if not warm:
                vectors = scores[self.embedding_columns].to_numpy(dtype=np.float32)
                self.embedding_scale = standardization(vectors)
                self.pca = PCA(n_components=self.pca_components, random_state=0)
                self.pca.fit((vectors - self.embedding_scale[0]) / self.embedding_scale[1])
        elif self.sources is None:
            self.score_scale = standardization(scores["score"])
        else:
            self.score_scale = {s: standardization(scores.loc[scores["source"] == s, "score"]) for s in self.sources}
        if not self.embedding_columns and self.use_topic_labels:
            self.label_columns = [c for c in scores.columns if c not in ["date", "publication", "score", "source"]]
        if not warm:
            self.publications = {}
        if self.use_publications and not warm:
            self.publications = {p: i + 1 for i, p in enumerate(sorted(scores["publication"].unique()))}
        features, publications = self.features(scores)
        sources = self.article_sources(scores)
        bag_numbers = self.months.get_indexer(windows)
        bags = torch.tensor(bag_numbers, device=self.device)
        # rows of every window, one array per source, a window has news when every source has articles in it
        source_numbers = np.zeros(len(scores), dtype=int) if sources is None else sources.cpu().numpy()
        n_sources = 1 if self.sources is None else len(self.sources)
        bag_rows = {b: [np.flatnonzero((bag_numbers == b) & (source_numbers == s)) for s in range(n_sources)]
                    for b in range(len(self.months))}

        known = cci.reindex(self.months)
        self.cci_scale = standardization(known)
        self.cci = torch.tensor(((known - self.cci_scale[0]) / self.cci_scale[1]).fillna(0).to_numpy(),
                                dtype=torch.float32, device=self.device)
        has_news = np.array([all(len(r) > 0 for r in bag_rows[b]) for b in range(len(self.months))])
        self.known = (has_news, known.notna().to_numpy())
        positions = self.target_positions(*self.known)
        train = torch.tensor(positions[:-self.validation_months], device=self.device)
        validation = torch.tensor(positions[-self.validation_months:], device=self.device)

        previous_networks = self.networks if warm else [None] * self.seeds
        self.networks, self.indexes = [], []
        for seed, previous in zip(range(self.seeds), previous_networks):
            network = self.train_network(seed, features, publications, sources, bags, bag_rows, train, validation,
                                         previous)
            with torch.no_grad():
                self.indexes.append(network.news_index(features, publications, bags, len(self.months), sources))
            self.networks.append(network)

    # prediction of the month after the last fitted cci from the articles of its release window, average of the
    # networks, nan if the window has no articles (of some source) or a lag is missing
    def predict(self, scores: pd.DataFrame) -> float:
        has_news, has_cci = (np.append(k, True) for k in self.known)
        if len(scores) == 0 or len(self.months) not in self.target_positions(has_news, has_cci):
            return np.nan
        if self.sources is not None and not set(self.sources) <= set(scores["source"]):
            return np.nan
        features, publications = self.features(scores)
        sources = self.article_sources(scores)
        bags = torch.zeros(len(scores), dtype=torch.long, device=self.device)
        position = torch.tensor([len(self.months)], device=self.device)
        cci = torch.cat([self.cci, torch.zeros(1, device=self.device)])
        predictions = []
        with torch.no_grad():
            for network, index in zip(self.networks, self.indexes):
                z = torch.cat([index, network.news_index(features, publications, bags, 1, sources)])
                predictions.append(network.rho(self.regressors(z, cci, position)).item())
        return float(np.mean(predictions)) * self.cci_scale[1] + self.cci_scale[0]
