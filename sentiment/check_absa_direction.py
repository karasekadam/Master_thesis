from sentiment_models.Classifier import Classifier

# how the absa classifier reads economic news: hand written sentences whose direction for households is known,
# the classifier was trained on reviews, so it may read the tone of the words instead of the household direction

# hand written sentences with the direction for households, for checking how the model reads economic news
direction_sentences = [
    ("Unemployment fell to 3.5% last month.", "unemployment", "positive"),
    ("Unemployment rose to 6% last month.", "unemployment", "negative"),
    ("Employers added 300,000 jobs in March.", "jobs", "positive"),
    ("The company announced layoffs of 5,000 workers.", "layoffs", "negative"),
    ("Hiring picked up across the country.", "hiring", "positive"),
    ("Wages grew at the fastest pace in a decade.", "wages", "positive"),
    ("Inflation rose to 8%, the highest in forty years.", "inflation", "negative"),
    ("Inflation slowed to 2% in June.", "inflation", "positive"),
    ("Gas prices jumped by 50 cents a gallon.", "gas prices", "negative"),
    ("Gas prices fell for the third week in a row.", "gas prices", "positive"),
    ("The Federal Reserve raised interest rates by half a point.", "interest rates", "negative"),
    ("The Federal Reserve cut interest rates to support the economy.", "interest rates", "positive"),
    ("Mortgage rates climbed to 7%.", "mortgage rates", "negative"),
    ("Home prices rose 10% from a year earlier.", "home prices", "positive"),
    ("Home sales slumped to the lowest level since 2010.", "home sales", "negative"),
    ("Stocks tumbled as investors feared a recession.", "stocks", "negative"),
    ("The stock market hit a record high.", "stock market", "positive"),
    ("Congress passed tax cuts for middle-class families.", "tax cuts", "positive"),
    ("The government shutdown left federal workers without pay.", "government shutdown", "negative"),
    ("The economy grew at a 4% annual rate.", "economy", "positive"),
    ("Economists warn that a recession is likely next year.", "recession", "negative"),
    ("New tariffs on Chinese goods will raise costs.", "tariffs", "negative"),
    ("The trade war between the two countries eased.", "trade war", "positive"),
]


def main(model_name: str = "yangheng/deberta-v3-base-absa-v1.1", batch_size: int = 64) -> None:
    model = Classifier(model_name, batch_size, max_length=256)
    print(f"{model_name} on {model.device}")
    probabilities = model.probabilities([sentence for sentence, _, _ in direction_sentences],
                                        [aspect for _, aspect, _ in direction_sentences])
    correct = 0
    for (sentence, aspect, expected), p in zip(direction_sentences, probabilities):
        predicted = max(p, key=p.get)
        correct += predicted == expected
        print(f"{expected:>8} {predicted:>8}  pos {p['positive']:.2f} neg {p['negative']:.2f} "
              f"neu {p['neutral']:.2f}  [{aspect}] {sentence}")
    print(f"\n{correct} of {len(direction_sentences)} in the household direction")


if __name__ == "__main__":
    MODEL_NAME = "yangheng/deberta-v3-base-absa-v1.1"
    BATCH_SIZE = 64

    main(MODEL_NAME, BATCH_SIZE)
