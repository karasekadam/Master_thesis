import torch
from torch import nn

poolings = ["mean", "weighted", "attention"]


# mean of the rows of values in every bag, bags holds the bag number of every row, empty bags get 0
def bag_mean(values: torch.Tensor, bags: torch.Tensor, n_bags: int) -> torch.Tensor:
    sums = torch.zeros(n_bags, values.shape[1], device=values.device).index_add_(0, bags, values)
    counts = torch.zeros(n_bags, device=values.device).index_add_(0, bags, torch.ones_like(values[:, 0]))
    return sums / counts.clamp(min=1).unsqueeze(1)


# softmax of the scores within every bag
def bag_softmax(scores: torch.Tensor, bags: torch.Tensor, n_bags: int) -> torch.Tensor:
    maxima = torch.full((n_bags,), -torch.inf, device=scores.device).scatter_reduce(0, bags, scores, "amax")
    e = torch.exp(scores - maxima[bags])
    sums = torch.zeros(n_bags, device=scores.device).index_add_(0, bags, e)
    return e / sums[bags]


# news index of the articles of one sentiment source: phi encodes every article (features and publication embedding),
# the pooling joins the articles of a release window into one vector, which is projected to the learned news index
class SourceEncoder(nn.Module):
    def __init__(self, n_features: int, n_publications: int, pooling: str, hidden_dim: int, encoding_dim: int,
                 index_dim: int) -> None:
        super().__init__()
        self.pooling = pooling
        # publication embedding, 0 is a publication unseen in the fit, none without publications
        self.publication = nn.Embedding(n_publications + 1, 4, padding_idx=0) if n_publications else None
        publication_dim = 4 if n_publications else 0
        self.phi = nn.Sequential(nn.Linear(n_features + publication_dim, hidden_dim), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Linear(hidden_dim, encoding_dim))
        if pooling == "weighted":
            self.importance = nn.Linear(encoding_dim, 1)
        elif pooling == "attention":
            self.attention = nn.Sequential(nn.Linear(encoding_dim, 16), nn.Tanh(), nn.Linear(16, 1))
        self.index = nn.Linear(encoding_dim, index_dim)

    # learned news index of every bag, n_bags x index_dim
    def forward(self, features: torch.Tensor, publications: torch.Tensor, bags: torch.Tensor,
                n_bags: int) -> torch.Tensor:
        if self.publication is not None:
            features = torch.cat([features, self.publication(publications)], dim=1)
        h = self.phi(features)
        if self.pooling == "mean":
            z = bag_mean(h, bags, n_bags)
        elif self.pooling == "weighted":
            z = bag_mean(torch.sigmoid(self.importance(h)) * h, bags, n_bags)
        else:
            a = bag_softmax(self.attention(h).squeeze(1), bags, n_bags)
            z = torch.zeros(n_bags, h.shape[1], device=h.device).index_add_(0, bags, a.unsqueeze(1) * h)
        return self.index(z)


# deep set over the articles of a release window: every sentiment source has its own encoder (phi, pooling and
# projection) giving its own learned news index, the news index z of the window is the indexes of all sources next to
# each other, rho is the linear regression of the cci on z, its lags and the cci lags
class DeepSetNetwork(nn.Module):
    def __init__(self, n_features: int, n_publications: int, pooling: str, hidden_dim: int, encoding_dim: int,
                 index_dim: int, n_regressors: int, n_sources: int = 1) -> None:
        super().__init__()
        self.encoders = nn.ModuleList([SourceEncoder(n_features, n_publications, pooling, hidden_dim, encoding_dim,
                                                     index_dim) for _ in range(n_sources)])
        self.rho = nn.Linear(n_regressors, 1)

    # learned news index of every bag, n_bags x (index_dim * number of sources), sources holds the source number of
    # every article
    def news_index(self, features: torch.Tensor, publications: torch.Tensor, bags: torch.Tensor, n_bags: int,
                   sources: torch.Tensor | None = None) -> torch.Tensor:
        if sources is None:
            return self.encoders[0](features, publications, bags, n_bags)
        indexes = []
        for s, encoder in enumerate(self.encoders):
            rows = sources == s
            indexes.append(encoder(features[rows], publications[rows], bags[rows], n_bags))
        return torch.cat(indexes, dim=1)
