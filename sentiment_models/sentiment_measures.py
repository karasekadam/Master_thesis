import math


# positive minus negative labels, as a share of all relevant labels (net_share), as a share of the clear ones only
# (balance, 0 when all are neutral) and as a count (sum, as in bis wp 1294), NaN when nothing is relevant
def calculate_net_sentiment_measures(labels: list[str]) -> dict[str, float]:
    positive = labels.count("positive")
    negative = labels.count("negative")
    relevant = positive + negative + labels.count("neutral")
    if relevant == 0:
        return {"net_share": math.nan, "balance": math.nan, "sum": math.nan}
    return {
        "net_share": (positive - negative) / relevant,
        "balance": (positive - negative) / (positive + negative) if positive + negative else 0.0,
        "sum": positive - negative,
    }


# measures of an article from the label probabilities of its parts (sentences, chunks or (chunk, topic) pairs) and the
# weights of the parts (words of a sentence, tokens of a chunk), NaN without parts:
#   mean       P(positive) - P(negative) averaged over the parts weighted by their weights
#   net_share  (positive - negative parts) / all parts, a part has its most probable label
#   balance    (positive - negative parts) / (positive + negative parts)
def part_measures(probabilities: list[dict[str, float]], weights: list[int]) -> dict[str, float]:
    if not probabilities:
        return {"mean": math.nan, "net_share": math.nan, "balance": math.nan}
    diffs = [p["positive"] - p["negative"] for p in probabilities]
    measures = calculate_net_sentiment_measures([max(p, key=p.get) for p in probabilities])
    return {
        "mean": sum(w * d for w, d in zip(weights, diffs)) / sum(weights),
        "net_share": measures["net_share"],
        "balance": measures["balance"],
    }
